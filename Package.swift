// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "BidirLMOmniMetal",
    platforms: [
        .macOS("26.2"),
    ],
    products: [
        .library(
            name: "BidirLMHost",
            targets: ["BidirLMHost"]
        ),
        .library(
            name: "BidirLMMetal",
            targets: ["BidirLMMetal"]
        ),
        .executable(
            name: "bidirlm-cli",
            targets: ["BidirLMCLI"]
        ),
    ],
    targets: [
        .target(
            name: "BidirLMHost",
            path: "swift/Sources/BidirLMHost",
            linkerSettings: [
                .linkedFramework("Accelerate"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("CoreGraphics"),
                .linkedFramework("ImageIO"),
            ]
        ),
        .target(
            name: "BidirLMMetal",
            dependencies: ["BidirLMHost"],
            path: "swift/Sources/BidirLMMetal",
            exclude: ["Shaders"],
            resources: [
                .copy("Resources/BidirLMShaders.metallib")
            ],
            linkerSettings: [
                .linkedFramework("Metal"),
                .linkedFramework("MetalPerformancePrimitives"),
            ]
        ),
        .executableTarget(
            name: "BidirLMCLI",
            dependencies: ["BidirLMMetal"],
            path: "swift/Sources/BidirLMCLI"
        ),
        .testTarget(
            name: "BidirLMHostTests",
            dependencies: ["BidirLMHost"],
            path: "swift/Tests/BidirLMHostTests"
        ),
        .testTarget(
            name: "BidirLMMetalTests",
            dependencies: ["BidirLMMetal", "BidirLMHost"],
            path: "swift/Tests/BidirLMMetalTests"
        ),
    ]
)
