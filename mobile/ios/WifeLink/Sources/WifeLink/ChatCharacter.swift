import CryptoKit
import Foundation

public enum ChatCharacter {
    public static func key(character: String) -> String? {
        let trimmed = character.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let identity = "id:\(trimmed)"
        return SHA256.hash(data: Data(identity.utf8)).prefix(8).map { String(format: "%02x", $0) }.joined()
    }
}
