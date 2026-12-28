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

    func testCharacterKeysAreSafeAndStable() throws {
        let traversal = try XCTUnwrap(cases["traversal_character"])
        let oldName = try XCTUnwrap(cases["old_name"])
        let newName = try XCTUnwrap(cases["new_name"])
        let expectedKey = try XCTUnwrap(cases["expected_traversal_key"])
        let charB = try XCTUnwrap(cases["character_b"])
        let roleA = try XCTUnwrap(cases["role_a"])
        let roleB = try XCTUnwrap(cases["role_b"])

        let key = try XCTUnwrap(ChatCharacter.key(character: traversal, name: oldName))
        XCTAssertEqual(key, expectedKey)
        XCTAssertEqual(key.count, 16)
        XCTAssertTrue(key.allSatisfy { $0.isHexDigit && !$0.isUppercase })
        XCTAssertEqual(key, ChatCharacter.key(character: traversal, name: newName))
        XCTAssertNotEqual(key, ChatCharacter.key(character: charB, name: oldName))
        XCTAssertNotEqual(key, ChatCharacter.key(character: "", name: traversal))
        XCTAssertNotEqual(ChatCharacter.key(character: "", name: roleA), ChatCharacter.key(character: "", name: roleB))
        XCTAssertEqual(ChatCharacter.key(character: "", name: roleA), ChatCharacter.key(character: "", name: roleA))
        XCTAssertNil(ChatCharacter.key(character: "", name: ""))
    }
}
