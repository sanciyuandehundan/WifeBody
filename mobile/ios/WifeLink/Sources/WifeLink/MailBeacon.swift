import Foundation
import Network
#if canImport(dnssd)
import dnssd
#endif

public struct MailConfig: Equatable {
    public let host: String
    public let port: UInt16
    public let user: String
    public let password: String

    private static let nonPublicSuffixes = [".internal", ".local", ".localhost", ".invalid", ".example", ".test"]
    private static let nonPublicExact: Set<String> = ["example.com", "example.org", "example.net"]

    private struct ProviderCatalog: Decodable {
        struct Entry: Decodable {
            let domains: [String]
            let host: String
            let port: UInt16
        }
        let providers: [Entry]
    }

    private static let knownProviders: [String: (host: String, port: UInt16)] = {
        guard let url = Bundle.module.url(forResource: "imap_providers", withExtension: "json"),
              let data = try? Data(contentsOf: url),
              let catalog = try? JSONDecoder().decode(ProviderCatalog.self, from: data) else {
            return [:]
        }
        var map: [String: (host: String, port: UInt16)] = [:]
        for entry in catalog.providers where !entry.host.isEmpty && entry.port > 0 {
            for domain in entry.domains {
                let key = domain.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                if !key.isEmpty {
                    map[key] = (entry.host, entry.port)
                }
            }
        }
        return map
    }()

    public static func inferKnownHost(for domain: String) -> (host: String, port: UInt16)? {
        let key = domain.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return knownProviders[key]
    }

    /// Discovers IMAPS server and port via RFC 6186 DNS SRV (`_imaps._tcp.<domain>`) when available.
    public static func discoverIMAPSRV(domain: String, timeout: TimeInterval = 2.0) -> (host: String, port: UInt16)? {
        let low = domain.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard low.contains("."), !nonPublicExact.contains(low),
              !nonPublicSuffixes.contains(where: { low.hasSuffix($0) }) else { return nil }
        #if canImport(dnssd)
        final class Context {
            var best: (priority: UInt16, host: String, port: UInt16)?
            let done = DispatchSemaphore(value: 0)
            var signaled = false
            func finish() {
                if !signaled {
                    signaled = true
                    done.signal()
                }
            }
        }
        let ctx = Context()
        let unmanaged = Unmanaged.passRetained(ctx)
        var sdRef: DNSServiceRef?
        let qname = "_imaps._tcp.\(low)"
        let err = DNSServiceQueryRecord(
            &sdRef,
            0,
            0,
            qname,
            UInt16(kDNSServiceType_SRV),
            UInt16(kDNSServiceClass_IN),
            { _, flags, _, errorCode, _, _, _, rdlen, rdata, _, rawCtx in
                guard let rawCtx else { return }
                let box = Unmanaged<Context>.fromOpaque(rawCtx).takeUnretainedValue()
                if errorCode == kDNSServiceErr_NoError, let rdata, rdlen > 6 {
                    let bytes = UnsafeRawBufferPointer(start: rdata, count: Int(rdlen))
                    let priority = (UInt16(bytes[0]) << 8) | UInt16(bytes[1])
                    let port = (UInt16(bytes[4]) << 8) | UInt16(bytes[5])
                    var labels: [String] = []
                    var idx = 6
                    while idx < bytes.count {
                        let len = Int(bytes[idx])
                        idx += 1
                        if len == 0 || idx + len > bytes.count { break }
                        if let lbl = String(bytes: bytes[idx..<(idx + len)], encoding: .utf8) {
                            labels.append(lbl)
                        }
                        idx += len
                    }
                    let host = labels.joined(separator: ".")
                    if !host.isEmpty && port > 0 {
                        if box.best == nil || priority < box.best!.priority {
                            box.best = (priority, host, port)
                        }
                    }
                }
                if (flags & DNSServiceFlags(kDNSServiceFlagsMoreComing)) == 0 {
                    box.finish()
                }
            },
            unmanaged.toOpaque()
        )
        guard err == kDNSServiceErr_NoError, let ref = sdRef else {
            unmanaged.release()
            return nil
        }
        let queue = DispatchQueue(label: "wife.imap.srv")
        DNSServiceSetDispatchQueue(ref, queue)
        _ = ctx.done.wait(timeout: .now() + timeout)
        DNSServiceRefDeallocate(ref)
        queue.sync {}
        let result = ctx.best.map { ($0.host, $0.port) }
        unmanaged.release()
        return result
        #else
        return nil
        #endif
    }

    public static func inferHost(for email: String, allowSRV: Bool = false) -> (host: String, port: UInt16)? {
        let trimmed = email.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let parts = trimmed.split(separator: "@", omittingEmptySubsequences: false)
        guard parts.count == 2, !parts[0].isEmpty, !parts[1].isEmpty else { return nil }
        let domain = String(parts[1])
        if let known = inferKnownHost(for: domain) {
            return known
        }
        if allowSRV {
            return discoverIMAPSRV(domain: domain)
        }
        return nil
    }

    public init?(fields: [String: Any]) {
        guard let rawUser = fields["user"] as? String,
              let password = fields["password"] as? String else { return nil }
        let rawHost = fields["host"] as? String ?? ""
        guard ![rawHost, rawUser, password].contains(where: { $0.utf8.contains(where: { $0 < 32 }) }) else { return nil }
        let user = rawUser.trimmingCharacters(in: .whitespaces)
        let trimmedHost = rawHost.trimmingCharacters(in: .whitespaces)
        let inferred = trimmedHost.isEmpty ? Self.inferHost(for: user) : nil
        let host = trimmedHost.isEmpty ? (inferred?.host ?? "") : trimmedHost
        let rawPort = fields["port"] ?? inferred?.port ?? 993
        let portText = String(describing: rawPort).trimmingCharacters(in: .whitespaces)
        guard let port = UInt16(portText.isEmpty ? "993" : portText), port > 0,
              !host.isEmpty, !user.isEmpty, !password.isEmpty
        else { return nil }
        self.host = host
        self.port = port
        self.user = user
        self.password = password
    }

    public var fields: [String: Any] { ["host": host, "port": Int(port), "user": user, "password": password] }
}

public enum MailBeacon {
    private static func payload(_ key: Data, _ dev: Data, _ here: [String: Any], _ context: String) throws -> String {
        var body = here.filter { ["name", "find", "lan", "away", "t"].contains($0.key) }
        if body["t"] == nil { body["t"] = Crypto.now() }
        return try Crypto.b64(Crypto.seal(key, body, aad: Data(context.utf8) + dev))
    }

    private static func decode(_ key: Data, _ dev: Data, _ text: String, _ prefix: String, _ context: String) -> [String: Any]? {
        let value = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard value.hasPrefix(prefix), let data = Crypto.unb64(String(value.dropFirst(prefix.count))),
              prefix + Crypto.b64(data) == value,
              let here = Crypto.open(key, data, aad: Data(context.utf8) + dev),
              here["t"] is NSNumber, here["name"] is String, here["find"] is String,
              here["lan"] is [String], here["away"] is [String] else { return nil }
        return here
    }

    public static func encodeMailBeacon(key: Data, dev: Data, here: [String: Any]) throws -> String {
        try "WME1:\(Crypto.b64(dev)):" + payload(key, dev, here, "wife-mail/1")
    }

    public static func decodeMailBeacon(key: Data, dev: Data, text: String) -> [String: Any]? {
        decode(key, dev, text, "WME1:\(Crypto.b64(dev)):", "wife-mail/1")
    }

    public static func encodeHereURI(key: Data, dev: Data, here: [String: Any]) throws -> String {
        try "wife://here?v=1&d=\(Crypto.b64(dev))&p=" + payload(key, dev, here, "wife-here/1")
    }

    public static func decodeHereURI(key: Data, dev: Data, uri: String) -> [String: Any]? {
        decode(key, dev, uri, "wife://here?v=1&d=\(Crypto.b64(dev))&p=", "wife-here/1")
    }

    // Synchronous interface called only on the dial worker queue; entire transaction shares one timeout.
    public static func fetchLatestBeacon(config: MailConfig, dev: Data, key: Data,
                                         timeout: TimeInterval = 12) throws -> [String: Any] {
        let tls = try MailTLS(config, timeout: timeout)
        defer { tls.connection.cancel() }
        return try MailReader(send: tls.send, receive: tls.receive).fetch(config, dev: dev, key: key)
    }
}

enum MailFailure: Error { case transport, invalidResponse, rejected, missing, noDraftsMailbox }

final class MailReader {
    private let send: (Data) throws -> Void
    private let receive: () throws -> Data
    private var buffer = Data()
    private var sequence = 0

    init(send: @escaping (Data) throws -> Void, receive: @escaping () throws -> Data) {
        self.send = send
        self.receive = receive
    }

    private static func quote(_ text: String) -> String {
        "\"" + text.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"") + "\""
    }

    static func drafts(_ lines: [String]) -> String? {
        var namedDrafts: String?
        for line in lines where line.uppercased().hasPrefix("* LIST (") {
            guard let end = line.range(of: ") ") else { continue }
            let flags = line[..<end.lowerBound].dropFirst(8).lowercased().split(separator: " ")
            let parts = line[end.upperBound...].split(separator: " ", maxSplits: 1)
            guard !line.utf8.contains(where: { $0 < 32 }), parts.count == 2, !flags.contains("\\noselect") else { continue }
            let name = String(parts[1]).trimmingCharacters(in: CharacterSet(charactersIn: "\""))
                .replacingOccurrences(of: "\\\"", with: "\"").replacingOccurrences(of: "\\\\", with: "\\")
            if flags.contains("\\drafts") { return name }
            let low = name.lowercased()
            if low == "drafts" || low.hasSuffix("/drafts") { namedDrafts = name }
        }
        return namedDrafts
    }

    private func more() throws {
        let chunk = try receive()
        guard !chunk.isEmpty, buffer.count + chunk.count <= 262144 else { throw MailFailure.invalidResponse }
        buffer.append(chunk)
    }

    private func line() throws -> String {
        let crlf = Data([13, 10])
        while true {
            if let end = buffer.range(of: crlf) {
                let text = String(decoding: buffer[..<end.lowerBound], as: UTF8.self)
                buffer.removeSubrange(buffer.startIndex..<end.upperBound)
                return text
            }
            try more()
        }
    }

    // Read the FETCH literal by exact byte count before matching tags; newlines inside the body do not terminate the command.
    private func command(_ request: String) throws -> (lines: [String], bodies: [String]) {
        sequence += 1
        let tag = "A\(sequence)"
        try send(Data("\(tag) \(request)\r\n".utf8))
        var lines = [String]()
        var bodies = [String]()
        while true {
            let text = try line()
            if text.hasPrefix(tag + " ") {
                guard text.uppercased().split(separator: " ").dropFirst().first == "OK" else { throw MailFailure.rejected }
                return (lines, bodies)
            }
            if text.last == "}", let start = text.lastIndex(of: "{"),
               let count = Int(text[text.index(after: start)...].dropLast()) {
                guard (0...65536).contains(count) else { throw MailFailure.invalidResponse }
                while buffer.count < count { try more() }
                let literal = String(decoding: buffer.prefix(count), as: UTF8.self)
                buffer.removeFirst(count)
                if text.uppercased().hasPrefix("* LIST ") {
                    lines.append(String(text[..<start]) + Self.quote(literal))
                } else {
                    bodies.append(literal)
                }
            } else {
                lines.append(text)
            }
        }
    }

    func fetch(_ config: MailConfig, dev: Data, key: Data) throws -> [String: Any] {
        guard try line().uppercased().hasPrefix("* OK") else { throw MailFailure.invalidResponse }
        _ = try command("LOGIN \(Self.quote(config.user)) \(Self.quote(config.password))")
        defer { _ = try? command("LOGOUT") }
        guard let folder = Self.drafts(try command("LIST \"\" \"*\"").lines) else {
            throw MailFailure.noDraftsMailbox
        }
        _ = try command("EXAMINE " + Self.quote(folder))
        let search = try command("SEARCH UNDELETED SUBJECT \"[WifeLink] \(Crypto.b64(dev))\"")
        let ids = search.lines.filter { $0.uppercased().hasPrefix("* SEARCH ") }
            .flatMap { $0.split(separator: " ").dropFirst(2).compactMap { Int($0) } }
        for id in ids.sorted(by: >).prefix(4) {
            let response = try command("FETCH \(id) BODY[TEXT]")
            for body in response.bodies {
                if let here = MailBeacon.decodeMailBeacon(key: key, dev: dev, text: body) { return here }
            }
        }
        throw MailFailure.missing
    }
}

// Each callback writes the result once and signals before the worker reads it. Caller cancels the connection on timeout.
private final class MailResult: @unchecked Sendable {
    let ready = DispatchSemaphore(value: 0)
    var data: Data?
    func finish(_ value: Data?) {
        data = value
        ready.signal()
    }

    func wait(_ deadline: DispatchTime) throws -> Data {
        guard ready.wait(timeout: deadline) == .success, let data else { throw MailFailure.transport }
        return data
    }
}

private final class MailTLS {
    let connection: NWConnection
    private let deadline: DispatchTime

    init(_ config: MailConfig, timeout: TimeInterval) throws {
        guard let port = NWEndpoint.Port(rawValue: config.port) else { throw MailFailure.transport }
        deadline = .now() + timeout
        connection = NWConnection(host: NWEndpoint.Host(config.host), port: port, using: .tls)
        connection.start(queue: DispatchQueue(label: "wife.imap"))
    }

    func send(_ data: Data) throws {
        let result = MailResult()
        connection.send(content: data, completion: .contentProcessed { error in
            result.finish(error == nil ? Data() : nil)
        })
        _ = try result.wait(deadline)
    }

    func receive() throws -> Data {
        let result = MailResult()
        connection.receive(minimumIncompleteLength: 1, maximumLength: 16384) { data, _, _, _ in
            result.finish(data)
        }
        return try result.wait(deadline)
    }
}
