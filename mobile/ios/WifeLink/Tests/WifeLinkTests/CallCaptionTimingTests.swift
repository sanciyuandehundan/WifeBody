import WifeLink
import XCTest

final class CallCaptionTimingTests: XCTestCase {
    func testLateFinalRearmsTwoSecondsEvenAfterOldCaptionDisappears() {
        var timing = CallCaptionTiming()
        XCTAssertTrue(timing.speech(9, on: true))
        XCTAssertTrue(timing.reply(9, voiced: true, follow: false, final: false))
        XCTAssertTrue(timing.speech(9, on: false))
        XCTAssertEqual(timing.hideAfter, 2)
        // Cleared captions hide on-screen text while keeping the active turn ID and ended flag.
        XCTAssertTrue(timing.reply(9, voiced: true, follow: false, final: true))
        XCTAssertFalse(timing.speaking)
        XCTAssertTrue(timing.ended)
        XCTAssertEqual(timing.hideAfter, 2)
        XCTAssertFalse(timing.speech(9, on: true))
        XCTAssertFalse(timing.reply(9, voiced: true, follow: false, final: true))
    }

    func testVoicedFinalMayWaitOnlyUntilSpeechStarts() {
        var timing = CallCaptionTiming()
        XCTAssertTrue(timing.reply(11, voiced: true, follow: false, final: true))
        XCTAssertEqual(timing.hideAfter, 30)
        XCTAssertTrue(timing.speech(11, on: true))
        XCTAssertNil(timing.hideAfter)
        XCTAssertTrue(timing.speech(11, on: false))
        XCTAssertEqual(timing.hideAfter, 2)
        XCTAssertTrue(timing.reply(12, voiced: false, follow: false, final: true))
        XCTAssertEqual(timing.hideAfter, 2)
    }

    func testEarlierTurnOrBeatCannotClearALaterCaption() {
        var timing = CallCaptionTiming()
        XCTAssertTrue(timing.speech(22, on: true))
        XCTAssertTrue(timing.reply(22, voiced: true, follow: true, final: false))
        XCTAssertFalse(timing.reply(22, voiced: true, follow: false, final: true))
        XCTAssertFalse(timing.speech(21, on: false))
        XCTAssertTrue(timing.speaking)
        XCTAssertNil(timing.hideAfter)
        XCTAssertTrue(timing.speech(22, on: false))
        XCTAssertTrue(timing.reply(22, voiced: true, follow: true, final: true))
        XCTAssertEqual(timing.hideAfter, 2)
        XCTAssertTrue(timing.speech(23, on: true))
        XCTAssertFalse(timing.reply(22, voiced: true, follow: true, final: true))
        XCTAssertNil(timing.hideAfter)
    }
}
