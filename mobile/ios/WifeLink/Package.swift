// swift-tools-version:5.9
import PackageDescription

// The phone's side of protocol.md, without UIKit: tested on a Mac with `swift test` against crates/wife-mobile/tests/fixtures/vectors.json.
let package = Package(
    name: "WifeLink",
    platforms: [.iOS("26.0"), .macOS(.v13)],
    products: [.library(name: "WifeLink", targets: ["WifeLink"]),
               .library(name: "WifeLocale", targets: ["WifeLocale"]),
               .library(name: "AudioRing", targets: ["AudioRing"])],
    targets: [
        .target(
            name: "WifeLink",
            resources: [.process("Resources")]
        ),
        .target(name: "WifeLocale"),
        .target(name: "AudioRing"),
        .testTarget(
            name: "WifeLinkTests",
            dependencies: ["WifeLink", "WifeLocale", "AudioRing"],
            exclude: ["fixtures"]
        ),
    ],
    cLanguageStandard: .c11
)
