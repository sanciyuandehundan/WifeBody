import CryptoKit
import Foundation

public enum ChatCharacter {
    public static func key(character: String, name: String) -> String? {
        guard !character.isEmpty || !name.isEmpty else { return nil }
        let identity = character.isEmpty ? "name:\(name)" : "id:\(character)"
        return SHA256.hash(data: Data(identity.utf8)).prefix(8).map { String(format: "%02x", $0) }.joined()
    }
}
