import Copus
import Foundation
import UIKit
import WifeLink

/// Single chat entry (protocol.md message): his text, voice, and photos, plus her replies.
struct Item: Identifiable, Codable, Equatable {
    enum Kind: String, Codable { case text, voice, photo }

    let id: String
    let his: Bool
    var t: Int64                    // ms
    var kind: Kind
    var text: String
    var ms = 0
    var pending = false
    var heard: Bool?
    var link: String?
    var deliveryError: String?

    var date: Date { Date(timeIntervalSince1970: TimeInterval(t) / 1000) }
}

/// Persists chat.json and attachments per character directory (strict filename sanitization prevents path traversal: audit-1117).
final class Chat {
    private struct History: Codable {
        var items: [Item]
    }

    private(set) var items: [Item] = []
    private(set) var key: String
    private let root: URL
    private var folder: URL {
        guard let safe = Self.safeName(key) else {
            preconditionFailure("Chat character key must be non-empty")
        }
        return root.appendingPathComponent("characters/\(safe)", isDirectory: true)
    }
    private var index: URL { folder.appendingPathComponent("chat.json") }
    private let pictures = NSCache<NSString, UIImage>()

    convenience init() {
        let root = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("chat", isDirectory: true)
        self.init(root: root, key: "unassigned")
    }

    private init(root: URL, key: String) {
        guard let safe = Self.safeName(key) else {
            preconditionFailure("Chat character key must be non-empty")
        }
        self.root = root
        self.key = safe
        load()
    }

    private static func safeName(_ raw: String) -> String? {
        let cleaned = raw.replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "\\", with: "_")
            .replacingOccurrences(of: "..", with: "_")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { return nil }
        return String(cleaned.prefix(96))
    }

    func switchCharacter(key: String) {
        guard let safe = Self.safeName(key), safe != self.key else { return }
        self.key = safe
        pictures.removeAllObjects()
        load()
    }

    func store(for key: String?) -> Chat? {
        guard let key, let safe = Self.safeName(key) else { return nil }
        guard safe != self.key else { return self }
        return Chat(root: root, key: safe)
    }

    private var historyReadable = false

    private func load() {
        items = []
        historyReadable = false
        do {
            let data = try Data(contentsOf: index)
            items = try JSONDecoder().decode(History.self, from: data).items
            historyReadable = true
        } catch let error as CocoaError where error.code == .fileReadNoSuchFile {
            historyReadable = true
        } catch {
            NSLog("Failed to load chat history; pausing writes to protect the existing file.")
        }
    }

    func clear() throws {
        if FileManager.default.fileExists(atPath: folder.path) { try FileManager.default.removeItem(at: folder) }
        items = []
        historyReadable = true
        pictures.removeAllObjects()
    }

    func has(_ id: String) -> Bool { items.contains { $0.id == id } }

    @discardableResult
    func add(_ item: Item, voice: Data? = nil, photo: Data? = nil) -> Bool {
        guard historyReadable,
              let voiceURL = file(item.id, "opus"),
              let photoURL = file(item.id, "jpg") else { return false }
        do {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            if let voice { try voice.write(to: voiceURL, options: .atomic) }
            if let photo { try photo.write(to: photoURL, options: .atomic) }
        } catch {
            if voice != nil { try? FileManager.default.removeItem(at: voiceURL) }
            if photo != nil { try? FileManager.default.removeItem(at: photoURL) }
            return false
        }
        var item = item
        if let last = items.last, item.t <= last.t { item.t = last.t + 1 }
        var candidate = items
        candidate.append(item)
        guard save(candidate) else {
            if voice != nil { try? FileManager.default.removeItem(at: voiceURL) }
            if photo != nil { try? FileManager.default.removeItem(at: photoURL) }
            return false
        }
        items = candidate
        return true
    }

    @discardableResult
    func update(_ id: String, voice: Data? = nil, _ change: (inout Item) -> Void) -> Bool {
        guard let voiceURL = file(id, "opus"),
              let at = items.firstIndex(where: { $0.id == id }) else { return false }
        let previousVoice = voice != nil ? (try? Data(contentsOf: voiceURL)) : nil
        if let voice {
            do {
                try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
                try voice.write(to: voiceURL, options: .atomic)
            } catch {
                return false
            }
        }
        var candidate = items
        change(&candidate[at])
        guard save(candidate) else {
            if voice != nil {
                if let previousVoice {
                    try? previousVoice.write(to: voiceURL, options: .atomic)
                } else {
                    try? FileManager.default.removeItem(at: voiceURL)
                }
            }
            return false
        }
        items = candidate
        return true
    }

    func voice(_ id: String) -> Data? { file(id, "opus").flatMap { try? Data(contentsOf: $0) } }
    func photo(_ id: String) -> Data? { file(id, "jpg").flatMap { try? Data(contentsOf: $0) } }

    func picture(_ id: String) -> UIImage? {
        if let kept = pictures.object(forKey: id as NSString) { return kept }
        guard let data = photo(id), let image = UIImage(data: data) else { return nil }
        pictures.setObject(image, forKey: id as NSString)
        return image
    }

    private func file(_ id: String, _ kind: String) -> URL? {
        guard let safe = Self.safeName(id) else { return nil }
        return folder.appendingPathComponent("\(safe).\(kind)")
    }

    @discardableResult
    private func save(_ snapshot: [Item]? = nil) -> Bool {
        do {
            let data = try JSONEncoder().encode(History(items: snapshot ?? items))
            try data.write(to: index, options: .atomic)
            return true
        } catch {
            return false
        }
    }
}

/// Message recording framing and Opus decoding (protocol.md audio encoding).
enum Recording {
    static func pack(_ frames: [Data]) -> Data {
        frames.reduce(into: Data()) { out, frame in
            out.append(UInt8(frame.count >> 8))
            out.append(UInt8(frame.count & 0xFF))
            out.append(frame)
        }
    }

    static func unpack(_ data: Data) -> [Data] {
        let bytes = [UInt8](data)
        var frames: [Data] = [], at = 0
        while at + 2 <= bytes.count {
            let size = Int(bytes[at]) << 8 | Int(bytes[at + 1])
            frames.append(Data(bytes[(at + 2)..<min(at + 2 + size, bytes.count)]))
            at += 2 + size
        }
        return frames
    }

    static func decode(_ data: Data, rate: Int32, channels: Int32 = 1) -> [Int16] {
        let ch = channels == 2 ? 2 : 1
        var error: Int32 = 0
        guard let decoder = opus_decoder_create(rate, Int32(ch), &error), error == 0 else { return [] }
        defer { opus_decoder_destroy(decoder) }
        var samples: [Int16] = [], out = [Int16](repeating: 0, count: 5760 * ch)
        for frame in unpack(data) {
            let n = frame.withUnsafeBytes { bytes in
                out.withUnsafeMutableBufferPointer {
                    opus_decode(decoder, bytes.bindMemory(to: UInt8.self).baseAddress, Int32(frame.count), $0.baseAddress!, 5760, 0)
                }
            }
            if n > 0 { samples += out[0..<(Int(n) * ch)] }
        }
        return samples
    }

    static func wav(_ samples: [Int16], rate: Int) -> Data {
        func le<T: FixedWidthInteger>(_ value: T) -> Data { withUnsafeBytes(of: value.littleEndian) { Data($0) } }
        let body = samples.withUnsafeBufferPointer { Data(buffer: $0) }
        var out = Data("RIFF".utf8) + le(UInt32(36 + body.count)) + Data("WAVEfmt ".utf8)
        out += le(UInt32(16)) + le(UInt16(1)) + le(UInt16(1)) + le(UInt32(rate)) + le(UInt32(rate * 2)) + le(UInt16(2)) + le(UInt16(16))
        return out + Data("data".utf8) + le(UInt32(body.count)) + body
    }
}
