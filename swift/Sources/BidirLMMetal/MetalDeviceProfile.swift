import Foundation
import Metal

/// Runtime Apple Silicon GPU hardware profile driving cross-chip (M1–M6, Base–Ultra) kernel dispatch
/// and memory budgeting for `BidirLMMetal`.
public struct MetalDeviceProfile: Sendable, Equatable {
    public enum ProfileError: Error, LocalizedError {
        case metal4Unsupported(String)

        public var errorDescription: String? {
            switch self {
            case .metal4Unsupported(let name):
                return "Metal 4 (MTLGPUFamily.metal4) is not supported on GPU '\(name)'. BidirLMMetal requires an Apple Silicon Mac (M1+) running macOS 26.2+."
            }
        }
    }

    public enum GPUTier: String, Sendable, Codable {
        /// M1 (`Apple7`) & M2 (`Apple8`): static register file (no Dynamic Caching).
        case legacyStaticReg = "legacy_static_reg"
        /// M3 & M4 (`Apple9`): Dynamic Caching, shader-ALU matrix pipeline.
        case dynamicCaching = "dynamic_caching"
        /// M5 (`Apple10`) & M6 (`Apple11`+): Dynamic Caching + per-core GPU Neural Accelerators (NAX).
        case neuralAccelerator = "neural_accelerator"
    }

    public enum ScaleClass: String, Sendable, Codable {
        case base   // 7-12 cores, 68-170 GB/s
        case pro    // 14-20 cores, 150-307 GB/s
        case max    // 24-40 cores, 300-614 GB/s
        case ultra  // 48-80 cores, 800-1228 GB/s
    }

    public enum NAXKernelMode: String, Sendable, Codable {
        case auto
        case native
        case tiled
    }

    public enum Preset: String, Sendable {
        case m1Base = "m1-base"
        case m1Max = "m1-max"
        case m4Base = "m4-base"
        case m4Max = "m4-max"
        case m5Base = "m5-base"
        case m5Max = "m5-max"
        case m5Ultra = "m5-ultra"
        case m6Base = "m6-base"
    }

    public let deviceName: String
    public let tier: GPUTier
    public let scale: ScaleClass
    public let workingSetGiB: Double
    public let naxMode: NAXKernelMode

    public let qmvMaxM: Int
    public let batchedQmvMaxM: Int
    public let preferBM64OnNarrowN: Bool
    public let useLowRegFallback: Bool
    public let useNAXKernels: Bool
    public let useNativeQuantMPP: Bool
    public let defaultInitialMaxSeq: Int
    public let maxAudioConvBatchChunks: Int

    public init(
        deviceName: String,
        tier: GPUTier,
        scale: ScaleClass,
        workingSetGiB: Double,
        naxMode: NAXKernelMode = .auto
    ) {
        self.deviceName = deviceName
        self.tier = tier
        self.scale = scale
        self.workingSetGiB = workingSetGiB
        self.naxMode = naxMode

        let isNAX = (tier == .neuralAccelerator)
        let useNative = isNAX && (naxMode != .tiled)
        self.useNAXKernels = isNAX
        self.useLowRegFallback = (tier == .legacyStaticReg)
        self.qmvMaxM = isNAX ? 8 : 4
        // Multi-row batched QMV fills the narrow gap (`5 <= M <= 8` on M1-M4) where single-row QMV
        // reloads weights 5-8x and BM=16 matrix tiles are <50% utilized; at M >= 9 matrix-ALU BM=16 wins.
        self.batchedQmvMaxM = 8
        self.preferBM64OnNarrowN = (scale == .base)
        self.useNativeQuantMPP = useNative

        if workingSetGiB <= 8.5 {
            self.defaultInitialMaxSeq = 512
            self.maxAudioConvBatchChunks = 1
        } else if workingSetGiB <= 28.0 {
            self.defaultInitialMaxSeq = 1024
            self.maxAudioConvBatchChunks = 2
        } else {
            self.defaultInitialMaxSeq = 2048
            self.maxAudioConvBatchChunks = 2
        }
    }

    public static func detect(device: MTLDevice, naxMode: NAXKernelMode = .auto) throws -> MetalDeviceProfile {
        guard device.supportsFamily(.metal4) else {
            throw ProfileError.metal4Unsupported(device.name)
        }

        let tier: GPUTier
        if device.supportsFamily(.apple10) {
            tier = .neuralAccelerator
        } else if device.supportsFamily(.apple9) {
            tier = .dynamicCaching
        } else {
            tier = .legacyStaticReg
        }

        let lower = device.name.lowercased()
        let scale: ScaleClass
        if lower.contains("ultra") {
            scale = .ultra
        } else if lower.contains("max") {
            scale = .max
        } else if lower.contains("pro") {
            scale = .pro
        } else {
            scale = .base
        }

        let workingSetGiB = Double(device.recommendedMaxWorkingSetSize) / 1_073_741_824.0
        return MetalDeviceProfile(
            deviceName: device.name,
            tier: tier,
            scale: scale,
            workingSetGiB: workingSetGiB,
            naxMode: naxMode
        )
    }

    public static func preset(_ preset: Preset, naxMode: NAXKernelMode = .auto) -> MetalDeviceProfile {
        switch preset {
        case .m1Base:
            return MetalDeviceProfile(deviceName: "Simulated Apple M1", tier: .legacyStaticReg, scale: .base, workingSetGiB: 5.3, naxMode: naxMode)
        case .m1Max:
            return MetalDeviceProfile(deviceName: "Simulated Apple M1 Max", tier: .legacyStaticReg, scale: .max, workingSetGiB: 21.3, naxMode: naxMode)
        case .m4Base:
            return MetalDeviceProfile(deviceName: "Simulated Apple M4", tier: .dynamicCaching, scale: .base, workingSetGiB: 10.7, naxMode: naxMode)
        case .m4Max:
            return MetalDeviceProfile(deviceName: "Simulated Apple M4 Max", tier: .dynamicCaching, scale: .max, workingSetGiB: 96.0, naxMode: naxMode)
        case .m5Base:
            return MetalDeviceProfile(deviceName: "Simulated Apple M5", tier: .neuralAccelerator, scale: .base, workingSetGiB: 10.7, naxMode: naxMode)
        case .m5Max:
            return MetalDeviceProfile(deviceName: "Simulated Apple M5 Max", tier: .neuralAccelerator, scale: .max, workingSetGiB: 96.0, naxMode: naxMode)
        case .m5Ultra:
            return MetalDeviceProfile(deviceName: "Simulated Apple M5 Ultra", tier: .neuralAccelerator, scale: .ultra, workingSetGiB: 192.0, naxMode: naxMode)
        case .m6Base:
            return MetalDeviceProfile(deviceName: "Simulated Apple M6", tier: .neuralAccelerator, scale: .base, workingSetGiB: 16.0, naxMode: naxMode)
        }
    }

    public var summary: String {
        let naxStr = useNAXKernels ? (useNativeQuantMPP ? "NAX-native" : "NAX-tiled") : "MPP-tiled"
        return "\(deviceName) [tier=\(tier.rawValue), scale=\(scale.rawValue), ws=\(String(format: "%.1f", workingSetGiB))GiB, qmm=\(naxStr), qmvMaxM=\(qmvMaxM), batchQmvMaxM=\(batchedQmvMaxM), initMaxSeq=\(defaultInitialMaxSeq)]"
    }
}
