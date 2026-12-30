//! Centralized mobile transport configuration (ports, usbmux endpoints, DHT bootstrap nodes).

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const DEFAULT_LINK_PORT: u16 = 18766;
pub const DEFAULT_USB_PHONE_PORT: u16 = 24680;
pub const DEFAULT_USBMUX_HOST: &str = "127.0.0.1";
pub const DEFAULT_USBMUX_PORT: u16 = 27015;

pub const DEFAULT_DHT_BOOTSTRAP: &[(&str, u16)] = &[
    ("router.bittorrent.com", 6881),
    ("dht.transmissionbt.com", 6881),
    ("dht.libtorrent.org", 25401),
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransportConfig {
    pub link_port: u16,
    pub usb_phone_port: u16,
    pub usbmux_host: String,
    pub usbmux_port: u16,
    pub dht_bootstrap: Vec<(String, u16)>,
}

impl Default for TransportConfig {
    fn default() -> Self {
        Self {
            link_port: DEFAULT_LINK_PORT,
            usb_phone_port: DEFAULT_USB_PHONE_PORT,
            usbmux_host: DEFAULT_USBMUX_HOST.to_owned(),
            usbmux_port: DEFAULT_USBMUX_PORT,
            dht_bootstrap: default_bootstrap_nodes(),
        }
    }
}

impl TransportConfig {
    pub fn usbmux_addr(&self) -> (&str, u16) {
        (&self.usbmux_host, self.usbmux_port)
    }

    pub fn to_pairing_value(&self) -> Value {
        let bootstrap: Vec<String> = self
            .dht_bootstrap
            .iter()
            .map(|(h, p)| format!("{h}:{p}"))
            .collect();
        json!({
            "link_port": self.link_port,
            "usb_phone_port": self.usb_phone_port,
            "dht_bootstrap": bootstrap,
        })
    }

    pub fn from_settings(settings: &Value) -> Self {
        let link_port = value_port(settings.get("link_port"))
            .or_else(|| env_port("WIFE_MOBILE_LINK_PORT"))
            .unwrap_or(DEFAULT_LINK_PORT);
        let usb_phone_port = value_port(settings.get("usb_phone_port"))
            .or_else(|| env_port("WIFE_USB_PHONE_PORT"))
            .unwrap_or(DEFAULT_USB_PHONE_PORT);
        let usbmux_host = settings
            .get("usbmux_host")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                std::env::var("WIFE_USBMUX_HOST")
                    .ok()
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or_else(|| DEFAULT_USBMUX_HOST.to_owned());
        let usbmux_port = value_port(settings.get("usbmux_port"))
            .or_else(|| env_port("WIFE_USBMUX_PORT"))
            .unwrap_or(DEFAULT_USBMUX_PORT);
        let dht_bootstrap = settings
            .get("dht_bootstrap")
            .map(parse_bootstrap_value)
            .filter(|v| !v.is_empty())
            .or_else(|| {
                std::env::var("WIFE_DHT_BOOTSTRAP")
                    .ok()
                    .map(|s| parse_bootstrap_str(&s))
                    .filter(|v| !v.is_empty())
            })
            .unwrap_or_else(default_bootstrap_nodes);

        Self {
            link_port,
            usb_phone_port,
            usbmux_host,
            usbmux_port,
            dht_bootstrap,
        }
    }
}

pub fn default_bootstrap_nodes() -> Vec<(String, u16)> {
    DEFAULT_DHT_BOOTSTRAP
        .iter()
        .map(|(h, p)| ((*h).to_owned(), *p))
        .collect()
}

fn value_port(val: Option<&Value>) -> Option<u16> {
    let raw = val?.as_u64()?;
    if (1..=65535).contains(&raw) {
        Some(raw as u16)
    } else {
        None
    }
}

fn env_port(name: &str) -> Option<u16> {
    let raw = std::env::var(name).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let val: u32 = trimmed.parse().ok()?;
    if (1..=65535).contains(&val) {
        Some(val as u16)
    } else {
        None
    }
}

pub fn parse_bootstrap_str(raw: &str) -> Vec<(String, u16)> {
    let mut out = Vec::new();
    for item in raw.split(',') {
        if let Some(pair) = parse_host_port(item) {
            out.push(pair);
        }
    }
    out
}

pub fn parse_bootstrap_value(raw: &Value) -> Vec<(String, u16)> {
    if let Some(s) = raw.as_str() {
        return parse_bootstrap_str(s);
    }
    let Some(arr) = raw.as_array() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in arr {
        if let Some(s) = item.as_str() {
            if let Some(pair) = parse_host_port(s) {
                out.push(pair);
            }
        } else if let Some(pair) = item.as_array() {
            if pair.len() == 2 {
                let host = pair[0].as_str().map(str::trim).unwrap_or("");
                if !host.is_empty() {
                    if let Some(port) = value_port(Some(&pair[1])) {
                        out.push((host.to_owned(), port));
                    }
                }
            }
        }
    }
    out
}

fn parse_host_port(raw: &str) -> Option<(String, u16)> {
    let trimmed = raw.trim();
    let (host_part, port_part) = trimmed.rsplit_once(':')?;
    let host = host_part.trim().trim_matches(|c| c == '[' || c == ']').trim();
    if host.is_empty() || !port_part.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let port: u32 = port_part.parse().ok()?;
    if (1..=65535).contains(&port) {
        Some((host.to_owned(), port as u16))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_bootstrap_nodes_from_string_and_array() {
        let from_str = parse_bootstrap_str("router.example.org:6881, [2001:db8::1]:25401, bad:0");
        assert_eq!(
            from_str,
            vec![
                ("router.example.org".to_owned(), 6881),
                ("2001:db8::1".to_owned(), 25401),
            ]
        );
        let from_arr = parse_bootstrap_value(&json!([
            ["a.example.org", 6881],
            "b.example.org:6882",
            ["bad.example.org", 70000]
        ]));
        assert_eq!(
            from_arr,
            vec![
                ("a.example.org".to_owned(), 6881),
                ("b.example.org".to_owned(), 6882),
            ]
        );
    }

    #[test]
    fn pairing_value_exports_transport_fields() {
        let cfg = TransportConfig::default();
        let val = cfg.to_pairing_value();
        assert_eq!(val["link_port"], 18766);
        assert_eq!(val["usb_phone_port"], 24680);
        assert_eq!(val["dht_bootstrap"].as_array().unwrap().len(), 3);
    }
}
