// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "SwiftModelHub",
    platforms: [.macOS("26.4"), .iOS("16.4"), .watchOS("27.0")],
    products: [.library(name: "SwiftModelHub", targets: ["SwiftModelHub"])],
    targets: [
        .target(name: "SwiftModelHub"),
        .testTarget(name: "SwiftModelHubTests", dependencies: ["SwiftModelHub"]),
    ],
    swiftLanguageModes: [.v6]
)
