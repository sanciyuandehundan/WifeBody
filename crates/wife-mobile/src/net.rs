//! Local adapter inspection and physical Wi-Fi/Ethernet NIC egress selection (bypasses TUN/VPN).

use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

const BT_HINTS: &[&str] = &[
    "apple mobile device ethernet",
    "bluetooth",
    "bthpan",
    "personal area",
];
const VIRTUAL_HINTS: &[&str] = &[
    "loopback",
    "virtual",
    "tunnel",
    "tap",
    "tun",
    "vpn",
    "hyper-v",
];

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LanInterface {
    pub index: u32,
    pub name: String,
    pub ip: Ipv4Addr,
    pub prefix_len: u8,
    pub has_gateway: bool,
    pub metric: u32,
}

impl LanInterface {
    pub fn contains_ip(&self, target: Ipv4Addr) -> bool {
        ipv4_in_subnet(target, self.ip, self.prefix_len)
    }
}

pub fn ipv4_in_subnet(target: Ipv4Addr, net_ip: Ipv4Addr, prefix_len: u8) -> bool {
    if prefix_len == 0 {
        return true;
    }
    let shift = 32u32.saturating_sub(prefix_len.min(32) as u32);
    let mask = if shift >= 32 { 0 } else { !0u32 << shift };
    (u32::from(target) & mask) == (u32::from(net_ip) & mask)
}

pub fn is_bt_pan_ipv4(ip: Ipv4Addr) -> bool {
    ipv4_in_subnet(ip, Ipv4Addr::new(172, 20, 10, 0), 28)
}

pub fn is_private_ipv4(ip: Ipv4Addr) -> bool {
    ipv4_in_subnet(ip, Ipv4Addr::new(10, 0, 0, 0), 8)
        || ipv4_in_subnet(ip, Ipv4Addr::new(172, 16, 0, 0), 12)
        || ipv4_in_subnet(ip, Ipv4Addr::new(192, 168, 0, 0), 16)
}

fn private_block(ip: Ipv4Addr) -> Option<u8> {
    if ipv4_in_subnet(ip, Ipv4Addr::new(10, 0, 0, 0), 8) {
        Some(1)
    } else if ipv4_in_subnet(ip, Ipv4Addr::new(172, 16, 0, 0), 12) {
        Some(2)
    } else if ipv4_in_subnet(ip, Ipv4Addr::new(192, 168, 0, 0), 16) {
        Some(3)
    } else {
        None
    }
}

pub fn is_global_ipv6(ip: Ipv6Addr) -> bool {
    // 2000::/3 (top 3 bits == 001).
    (ip.segments()[0] & 0xe000) == 0x2000
}

pub fn is_virtual_name(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    VIRTUAL_HINTS.iter().any(|h| low.contains(h))
}

pub fn is_bt_pan_nic(name: &str, ips: &[IpAddr]) -> bool {
    let low = name.to_ascii_lowercase();
    if BT_HINTS.iter().any(|h| low.contains(h)) {
        return true;
    }
    ips.iter().any(|ip| match ip {
        IpAddr::V4(v4) => is_bt_pan_ipv4(*v4),
        IpAddr::V6(_) => false,
    })
}

pub fn format_addr(host: &str, port: u16) -> String {
    if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// Ranks physical LAN NICs for sending to a private IPv4 target (matches `net.py:lan_route`).
pub fn lan_route<'a>(interfaces: &'a [LanInterface], host: &str) -> Option<&'a LanInterface> {
    let target: Ipv4Addr = host.parse().ok()?;
    let block = private_block(target)?;
    interfaces
        .iter()
        .filter(|nic| {
            nic.contains_ip(target)
                || (nic.has_gateway && !is_bt_pan_nic(&nic.name, &[IpAddr::V4(nic.ip)]))
        })
        .max_by_key(|nic| {
            let prefix_rank = if nic.contains_ip(target) {
                nic.prefix_len as i32
            } else {
                -1
            };
            let same_block = private_block(nic.ip) == Some(block);
            (prefix_rank, nic.has_gateway, same_block, -(nic.metric as i64))
        })
}

#[derive(Debug, Clone)]
struct AdapterInfo {
    index: u32,
    name: String,
    description: String,
    if_type: u32,
    oper_status: u32,
    has_gateway: bool,
    metric: u32,
    v4_addrs: Vec<(Ipv4Addr, u8)>,
    v6_addrs: Vec<Ipv6Addr>,
}

#[cfg(windows)]
fn enumerate_adapters() -> Result<Vec<AdapterInfo>> {
    use windows_sys::Win32::Foundation::{ERROR_BUFFER_OVERFLOW, ERROR_NO_DATA, NO_ERROR};
    use windows_sys::Win32::NetworkManagement::IpHelper::{
        GetAdaptersAddresses, GAA_FLAG_INCLUDE_GATEWAYS, GAA_FLAG_INCLUDE_PREFIX,
        IP_ADAPTER_ADDRESSES_LH,
    };
    use windows_sys::Win32::Networking::WinSock::{
        AF_INET, AF_INET6, AF_UNSPEC, SOCKADDR_IN, SOCKADDR_IN6,
    };

    let flags = GAA_FLAG_INCLUDE_GATEWAYS | GAA_FLAG_INCLUDE_PREFIX;
    let mut size: u32 = 32 * 1024;
    let mut buf: Vec<u64>;
    loop {
        buf = vec![0u64; (size as usize).div_ceil(std::mem::size_of::<u64>())];
        let err = unsafe {
            GetAdaptersAddresses(
                AF_UNSPEC as u32,
                flags,
                std::ptr::null_mut(),
                buf.as_mut_ptr() as *mut IP_ADAPTER_ADDRESSES_LH,
                &mut size,
            )
        };
        if err == ERROR_BUFFER_OVERFLOW {
            continue;
        }
        if err == ERROR_NO_DATA {
            return Ok(Vec::new());
        }
        if err != NO_ERROR {
            bail!("GetAdaptersAddresses failed with error {err}");
        }
        break;
    }

    let mut result = Vec::new();
    let mut node = buf.as_ptr() as *const IP_ADAPTER_ADDRESSES_LH;
    while !node.is_null() {
        let nic = unsafe { &*node };
        let index = unsafe { nic.Anonymous1.Anonymous.IfIndex };
        let name = unsafe { wide_ptr_to_string(nic.FriendlyName) };
        let description = unsafe { wide_ptr_to_string(nic.Description) };
        let has_gateway = !nic.FirstGatewayAddress.is_null();

        let mut v4_addrs = Vec::new();
        let mut v6_addrs = Vec::new();
        let mut ua = nic.FirstUnicastAddress;
        while !ua.is_null() {
            let entry = unsafe { &*ua };
            let sa = entry.Address.lpSockaddr;
            if !sa.is_null() {
                let family = unsafe { (*sa).sa_family };
                if family == AF_INET {
                    let sin = unsafe { &*(sa as *const SOCKADDR_IN) };
                    let bytes = unsafe { sin.sin_addr.S_un.S_addr.to_ne_bytes() };
                    v4_addrs.push((Ipv4Addr::from(bytes), entry.OnLinkPrefixLength));
                } else if family == AF_INET6 {
                    let sin6 = unsafe { &*(sa as *const SOCKADDR_IN6) };
                    let bytes = unsafe { sin6.sin6_addr.u.Byte };
                    v6_addrs.push(Ipv6Addr::from(bytes));
                }
            }
            ua = entry.Next;
        }

        result.push(AdapterInfo {
            index,
            name,
            description,
            if_type: nic.IfType,
            oper_status: nic.OperStatus as u32,
            has_gateway,
            metric: nic.Ipv4Metric,
            v4_addrs,
            v6_addrs,
        });
        node = nic.Next;
    }
    Ok(result)
}

#[cfg(windows)]
unsafe fn wide_ptr_to_string(ptr: *const u16) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let mut len = 0usize;
    while *ptr.add(len) != 0 {
        len += 1;
    }
    String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len))
}

#[cfg(not(windows))]
fn enumerate_adapters() -> Result<Vec<AdapterInfo>> {
    Ok(Vec::new())
}

pub fn lan_interfaces() -> Result<Vec<LanInterface>> {
    let mut out = Vec::new();
    for nic in enumerate_adapters()? {
        // OperStatus == 1 (Up), IfType in (6 Ethernet, 71 IEEE 802.11).
        if nic.oper_status != 1 || (nic.if_type != 6 && nic.if_type != 71) || nic.index == 0 {
            continue;
        }
        let combined = format!("{} {}", nic.name, nic.description);
        if is_virtual_name(&combined) {
            continue;
        }
        for (ip, prefix) in nic.v4_addrs {
            if is_private_ipv4(ip) {
                out.push(LanInterface {
                    index: nic.index,
                    name: nic.name.clone(),
                    ip,
                    prefix_len: prefix,
                    has_gateway: nic.has_gateway,
                    metric: nic.metric,
                });
            }
        }
    }
    Ok(out)
}

pub fn lan_ipv4() -> Vec<String> {
    let mut found = BTreeSet::new();
    let Ok(adapters) = enumerate_adapters() else {
        return Vec::new();
    };
    for nic in adapters {
        if nic.oper_status != 1 {
            continue;
        }
        let combined = format!("{} {}", nic.name, nic.description);
        if is_virtual_name(&combined) {
            continue;
        }
        for (ip, _) in nic.v4_addrs {
            if is_private_ipv4(ip) {
                found.insert(ip.to_string());
            }
        }
    }
    found.into_iter().collect()
}

pub fn global_ipv6(exclude_bt_pan: bool) -> Vec<String> {
    let mut found = BTreeSet::new();
    let Ok(adapters) = enumerate_adapters() else {
        return Vec::new();
    };
    for nic in adapters {
        if nic.oper_status != 1 {
            continue;
        }
        if exclude_bt_pan {
            let mut all_ips: Vec<IpAddr> = nic
                .v4_addrs
                .iter()
                .map(|(ip, _)| IpAddr::V4(*ip))
                .collect();
            all_ips.extend(nic.v6_addrs.iter().copied().map(IpAddr::V6));
            let combined = format!("{} {}", nic.name, nic.description);
            if is_bt_pan_nic(&combined, &all_ips) {
                continue;
            }
        }
        for ip in nic.v6_addrs {
            if is_global_ipv6(ip) {
                found.insert(ip.to_string());
            }
        }
    }
    found.into_iter().collect()
}

/// Sets `IP_UNICAST_IF` on a Windows IPv4 UDP socket so traffic bypasses TUN/VPN default routes.
#[cfg(windows)]
pub fn set_ipv4_unicast_if(sock: &std::net::UdpSocket, if_index: u32) -> std::io::Result<()> {
    use std::os::windows::io::AsRawSocket;
    use windows_sys::Win32::Networking::WinSock::{setsockopt, IPPROTO_IP, IP_UNICAST_IF};

    let raw = sock.as_raw_socket() as usize;
    // Winsock expects the interface index in network byte order (big-endian DWORD).
    let opt = if_index.to_be_bytes();
    let rc = unsafe {
        setsockopt(
            raw,
            IPPROTO_IP,
            IP_UNICAST_IF,
            opt.as_ptr(),
            opt.len() as i32,
        )
    };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(windows))]
pub fn set_ipv4_unicast_if(_sock: &std::net::UdpSocket, _if_index: u32) -> std::io::Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lan_route_prefers_exact_subnet_and_excludes_bt_pan_gateway_fallback() {
        let wifi = LanInterface {
            index: 12,
            name: "Wi-Fi".to_owned(),
            ip: Ipv4Addr::new(192, 168, 1, 10),
            prefix_len: 24,
            has_gateway: true,
            metric: 25,
        };
        let hotspot = LanInterface {
            index: 15,
            name: "Bluetooth Network Connection".to_owned(),
            ip: Ipv4Addr::new(172, 20, 10, 2),
            prefix_len: 28,
            has_gateway: true,
            metric: 5,
        };
        let list = [wifi.clone(), hotspot.clone()];
        assert_eq!(lan_route(&list, "192.168.1.55").unwrap().index, 12);
        assert_eq!(lan_route(&list, "172.20.10.1").unwrap().index, 15);
        // Different private subnet must fall back to Wi-Fi gateway, never BT-PAN!
        assert_eq!(lan_route(&list, "10.0.0.5").unwrap().index, 12);
        // Public IPv4 returns None (uses system route).
        assert!(lan_route(&list, "8.8.8.8").is_none());
    }

    #[test]
    fn classifies_ipv6_global_and_bt_pan_correctly() {
        assert!(is_global_ipv6("2001:db8::1".parse().unwrap()));
        assert!(!is_global_ipv6("fe80::1".parse().unwrap()));
        assert!(!is_global_ipv6("fd00::1".parse().unwrap()));
        assert!(is_bt_pan_nic("Wi-Fi", &[IpAddr::V4(Ipv4Addr::new(172, 20, 10, 3))]));
        assert!(is_bt_pan_nic("Apple Mobile Device Ethernet", &[]));
        assert!(!is_bt_pan_nic("Wi-Fi", &[IpAddr::V4(Ipv4Addr::new(192, 168, 1, 2))]));
    }
}
