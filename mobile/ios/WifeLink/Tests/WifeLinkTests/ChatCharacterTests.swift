import Foundation
import XCTest
import WifeLink

final class ChatCharacterTests: XCTestCase {
    private let cases: [String: String] = {
        var dir = URL(fileURLWithPath: #filePath)
        dir.deleteLastPathComponent()
        let data = try! Data(contentsOf: dir.appendingPathComponent("fixtures/chat_character_cases.json"))
        return try! JSONSerialization.jsonObject(with: data) as! [String: String]
    }()

    func testCharacterKeysRequireCanonicalIdAndRejectEmpty() throws {
        let traversal = try XCTUnwrap(cases["traversal_character"])
        let expectedKey = try XCTUnwrap(cases["expected_traversal_key"])
        let charB = try XCTUnwrap(cases["character_b"])

        let key = try XCTUnwrap(ChatCharacter.key(character: traversal))
        XCTAssertEqual(key, expectedKey)
        XCTAssertEqual(key.count, 16)
        XCTAssertTrue(key.allSatisfy { $0.isHexDigit && !$0.isUppercase })
        XCTAssertNotEqual(key, ChatCharacter.key(character: charB))
        XCTAssertNil(ChatCharacter.key(character: ""))
        XCTAssertNil(ChatCharacter.key(character: "   "))
    }
}
