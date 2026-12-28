import Darwin
import Foundation

/// Active IPv4 network interface subnet discovered dynamically from the OS via `getifaddrs`.
public struct InterfaceSubnet: Equatable, Sendable {
    public let name: String
    public let network: UInt32
    public let mask: UInt32
    public let isTetherBridge: Bool

    public init(name: String, network: UInt32, mask: UInt32, isTetherBridge: Bool) {
        self.name = name
        self.network = network & mask
        self.mask = mask
        self.isTetherBridge = isTetherBridge
    }

    public init?(name: String, address: String, netmask: String, isTetherBridge: Bool? = nil) {
        guard let addr = Endpoint.parseIPv4HostOrder(address),
              let mask = Endpoint.parseIPv4HostOrder(netmask) else { return nil }
        let bridge = isTetherBridge ?? Self.isBridgeInterfaceName(name)
        self.init(name: name, network: addr & mask, mask: mask, isTetherBridge: bridge)
    }

    public static func isBridgeInterfaceName(_ name: String) -> Bool {
        name.hasPrefix("bridge") || name.hasPrefix("ap")
    }
}

/// Dynamic local interface inspection using BSD `getifaddrs` (zero hardcoded LAN or hotspot CIDRs).
public enum NetworkInterfaces {
    /// Safely reads an IPv4 address from a BSD `sockaddr` pointer using bounded `memcpy`,
    /// handling Darwin's truncated `ifa_netmask` `sa_len` records (`5..8` bytes for `/8../32`).
    internal static func ipv4HostOrder(from sa: UnsafePointer<sockaddr>, allowTruncated: Bool) -> UInt32? {
        let saLen = Int(sa.pointee.sa_len)
        let minLen = allowTruncated ? 5 : 8
        guard saLen >= minLen else { return nil }
        var sin = sockaddr_in()
        let copyLen = min(saLen, MemoryLayout<sockaddr_in>.size)
        memcpy(&sin, sa, copyLen)
        return UInt32(bigEndian: sin.sin_addr.s_addr)
    }

    public static func localIPv4Subnets() -> [InterfaceSubnet] {
        var head: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&head) == 0, let first = head else { return [] }
        defer { freeifaddrs(first) }
        var subnets: [InterfaceSubnet] = []
        var cursor: UnsafeMutablePointer<ifaddrs>? = first
        while let entry = cursor {
            defer { cursor = entry.pointee.ifa_next }
            let flags = entry.pointee.ifa_flags
            guard (flags & UInt32(IFF_UP)) != 0, (flags & UInt32(IFF_LOOPBACK)) == 0 else { continue }
            guard let addrPtr = entry.pointee.ifa_addr,
                  addrPtr.pointee.sa_family == sa_family_t(AF_INET),
                  let maskPtr = entry.pointee.ifa_netmask,
                  let namePtr = entry.pointee.ifa_name else { continue }
            guard let addr = ipv4HostOrder(from: addrPtr, allowTruncated: false),
                  let mask = ipv4HostOrder(from: maskPtr, allowTruncated: true),
                  mask != 0 else { continue }
            let name = String(cString: namePtr)
            let subnet = InterfaceSubnet(
                name: name,
                network: addr & mask,
                mask: mask,
                isTetherBridge: InterfaceSubnet.isBridgeInterfaceName(name)
            )
            if !subnets.contains(subnet) {
                subnets.append(subnet)
            }
        }
        return subnets
    }
}

/// Canonical address format from protocol.md: "1.2.3.4:5" or "[2001:db8::1]:5".
public struct Endpoint: Hashable, CustomStringConvertible {
    public let host: String
    public let port: UInt16

    public init(host: String, port: UInt16) {
        self.host = host
        self.port = port
    }

    public init?(_ text: String) {
        guard let colon = text.lastIndex(of: ":"), let port = UInt16(text[text.index(after: colon)...]) else { return nil }
        self.init(host: String(text[..<colon]).trimmingCharacters(in: CharacterSet(charactersIn: "[]")), port: port)
    }

    public var v6: Bool { host.contains(":") }
    public var description: String { v6 ? "[\(host)]:\(port)" : "\(host):\(port)" }

    public static func parseIPv4HostOrder(_ text: String) -> UInt32? {
        var addr = in_addr()
        guard inet_pton(AF_INET, text, &addr) == 1 else { return nil }
        return UInt32(bigEndian: addr.s_addr)
    }

    public var ipv4HostOrder: UInt32? {
        guard !v6 else { return nil }
        return Self.parseIPv4HostOrder(host)
    }

    public func matches(_ subnet: InterfaceSubnet) -> Bool {
        guard let ip = ipv4HostOrder else { return false }
        return (ip & subnet.mask) == subnet.network
    }

    /// True when this endpoint belongs to an active local tethered bridge / hotspot / PAN subnet.
    public func isTetheredBridge(in subnets: [InterfaceSubnet] = NetworkInterfaces.localIPv4Subnets()) -> Bool {
        subnets.contains { $0.isTetherBridge && matches($0) }
    }

    /// True when this endpoint belongs to an active non-tethered local LAN interface subnet (e.g. Wi-Fi).
    public func isDirectLocalInterface(in subnets: [InterfaceSubnet] = NetworkInterfaces.localIPv4Subnets()) -> Bool {
        subnets.contains { !$0.isTetherBridge && matches($0) }
    }
}

/// Dual-stack UDP socket: idempotent close preventing FD reuse races, network-handoff staleness detection, and NAT64 synthesis on IPv6-only cellular.
final class Sockets {
    private let lock = NSLock()
    private var v4: Int32
    private var v6: Int32
    private var closed = false
    private(set) var dead = false
    var onDead: () -> Void = {}
    private let sending = DispatchQueue(label: "link-send")

    init(received: @escaping (Data, Endpoint) -> Void) {
        let four = socket(AF_INET, SOCK_DGRAM, 0)
        if four >= 0 {
            var noSigPipe: Int32 = 1
            setsockopt(four, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))
            var any4 = sockaddr_in()
            any4.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
            any4.sin_family = sa_family_t(AF_INET)
            _ = withUnsafePointer(to: &any4) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(four, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) } }
        }
        let six = socket(AF_INET6, SOCK_DGRAM, 0)
        if six >= 0 {
            var noSigPipe: Int32 = 1
            setsockopt(six, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))
            var only: Int32 = 1
            setsockopt(six, IPPROTO_IPV6, IPV6_V6ONLY, &only, socklen_t(MemoryLayout<Int32>.size))
            var any6 = sockaddr_in6()
            any6.sin6_len = UInt8(MemoryLayout<sockaddr_in6>.size)
            any6.sin6_family = sa_family_t(AF_INET6)
            _ = withUnsafePointer(to: &any6) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(six, $0, socklen_t(MemoryLayout<sockaddr_in6>.size)) } }
        }
        v4 = four
        v6 = six
        for fd in [four, six] where fd >= 0 {
            Thread { [weak self] in self?.receiveLoop(fd, received) }.start()
        }
    }

    /// Idempotent socket close to avoid double-closing a reused file descriptor during background reconnects (audit-1117).
    func close() {
        lock.lock()
        if closed {
            lock.unlock()
            return
        }
        closed = true
        let fd4 = v4, fd6 = v6
        v4 = -1
        v6 = -1
        lock.unlock()
        if fd4 >= 0 { Darwin.close(fd4) }
        if fd6 >= 0 { Darwin.close(fd6) }
    }

    private func currentFDs() -> (Int32, Int32) {
        lock.lock()
        defer { lock.unlock() }
        return (v4, v6)
    }

    private func markDeadIfUnexpected() {
        var notify = false
        lock.lock()
        if !closed && !dead {
            dead = true
            notify = true
        }
        lock.unlock()
        if notify { onDead() }
    }

    /// Thread-safe ordered send; synthesizes NAT64 IPv6 addresses via system getaddrinfo on IPv6-only cellular (zero STUN).
    func send(_ data: Data, to e: Endpoint) {
        sending.async { [weak self] in
            guard let self else { return }
            let (fd4, fd6) = self.currentFDs()
            if e.v6 {
                guard fd6 >= 0 else { return }
                var a = sockaddr_in6()
                a.sin6_len = UInt8(MemoryLayout<sockaddr_in6>.size)
                a.sin6_family = sa_family_t(AF_INET6)
                a.sin6_port = e.port.bigEndian
                guard inet_pton(AF_INET6, e.host, &a.sin6_addr) == 1 else { return }
                let sent = data.withUnsafeBytes { buffer in
                    withUnsafePointer(to: &a) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                        sendto(fd6, buffer.baseAddress, data.count, 0, $0, socklen_t(MemoryLayout<sockaddr_in6>.size)) } }
                }
                if sent < 0 && (errno == EBADF || errno == ENOTCONN) { self.markDeadIfUnexpected() }
            } else {
                var sent = -1
                if fd4 >= 0 {
                    var a = sockaddr_in()
                    a.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
                    a.sin_family = sa_family_t(AF_INET)
                    a.sin_port = e.port.bigEndian
                    if inet_pton(AF_INET, e.host, &a.sin_addr) == 1 {
                        sent = data.withUnsafeBytes { buffer in
                            withUnsafePointer(to: &a) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                                sendto(fd4, buffer.baseAddress, data.count, 0, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) } }
                        }
                    }
                }
                if sent < 0 && fd6 >= 0 {
                    Self.sendViaNAT64(fd6: fd6, data: data, host: e.host, port: e.port)
                }
            }
        }
    }

    private static func sendViaNAT64(fd6: Int32, data: Data, host: String, port: UInt16) {
        var hints = addrinfo()
        hints.ai_family = AF_INET6
        hints.ai_socktype = SOCK_DGRAM
        hints.ai_protocol = IPPROTO_UDP
        hints.ai_flags = AI_DEFAULT
        var res: UnsafeMutablePointer<addrinfo>?
        guard getaddrinfo(host, String(port), &hints, &res) == 0, let first = res else { return }
        defer { freeaddrinfo(first) }
        var cur: UnsafeMutablePointer<addrinfo>? = first
        while let info = cur {
            if info.pointee.ai_family == AF_INET6, let addr = info.pointee.ai_addr {
                let len = info.pointee.ai_addrlen
                let n = data.withUnsafeBytes { buffer in
                    sendto(fd6, buffer.baseAddress, data.count, 0, addr, len)
                }
                if n >= 0 { break }
            }
            cur = info.pointee.ai_next
        }
    }

    private func receiveLoop(_ fd: Int32, _ received: (Data, Endpoint) -> Void) {
        var buffer = [UInt8](repeating: 0, count: 65536)
        while true {
            var storage = sockaddr_storage()
            var length = socklen_t(MemoryLayout<sockaddr_storage>.size)
            let n = withUnsafeMutablePointer(to: &storage) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                recvfrom(fd, &buffer, buffer.count, 0, $0, &length) } }
            if n < 0 {
                let err = errno
                if err == EINTR || err == EAGAIN { continue }
                markDeadIfUnexpected()
                return
            }
            if let from = Self.endpoint(&storage) { received(Data(buffer[0..<n]), from) }
        }
    }

    private static func endpoint(_ storage: inout sockaddr_storage) -> Endpoint? {
        var text = [CChar](repeating: 0, count: Int(INET6_ADDRSTRLEN))
        switch Int32(storage.ss_family) {
        case AF_INET:
            return withUnsafePointer(to: &storage) { $0.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { a in
                var address = a.pointee.sin_addr
                inet_ntop(AF_INET, &address, &text, socklen_t(text.count))
                return Endpoint(host: String(cString: text), port: UInt16(bigEndian: a.pointee.sin_port))
            } }
        case AF_INET6:
            return withUnsafePointer(to: &storage) { $0.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { a in
                var address = a.pointee.sin6_addr
                inet_ntop(AF_INET6, &address, &text, socklen_t(text.count))
                return Endpoint(host: String(cString: text), port: UInt16(bigEndian: a.pointee.sin6_port))
            } }
        default:
            return nil
        }
    }
}
