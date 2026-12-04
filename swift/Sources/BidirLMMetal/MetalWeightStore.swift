import Darwin
import Foundation
@_exported import BidirLMHost
import Metal

/// Zero-copy `mmap`-backed `.bidirmetal` weight store mapped directly into a single unified-memory `MTLBuffer`.
public final class MetalWeightStore: @unchecked Sendable {
    public struct QuantWeight: Sendable, Equatable {
        public let qOff: Int
        public let sOff: Int
        public let isUInt4: Bool
    }

    public enum TowerWeight: Sendable, Equatable {
        case fp16(offset: Int)
        case int8G32(qOff: Int, sOff: Int)
    }

    public struct TensorEntry: Sendable, Codable {
        public let dtype: String
        public let shape: [Int]
        public let offset: Int
        public let bytes: Int
        public let scalesOffset: Int?
        public let scalesBytes: Int?

        enum CodingKeys: String, CodingKey {
            case dtype, shape, offset, bytes
            case scalesOffset = "scales_offset"
            case scalesBytes = "scales_bytes"
        }
    }

    public struct TextConfig: Sendable, Codable {
        public let hiddenSize: Int
        public let intermediateSize: Int
        public let numHiddenLayers: Int
        public let numAttentionHeads: Int
        public let numKeyValueHeads: Int
        public let headDim: Int
        public let rotaryDim: Int
        public let rmsNormEps: Float
        public let vocabSize: Int
        public let ropeTheta: Double
        public let mropeSection: [Int]

        enum CodingKeys: String, CodingKey {
            case hiddenSize = "hidden_size"
            case intermediateSize = "intermediate_size"
            case numHiddenLayers = "num_hidden_layers"
            case numAttentionHeads = "num_attention_heads"
            case numKeyValueHeads = "num_key_value_heads"
            case headDim = "head_dim"
            case rotaryDim = "rotary_dim"
            case rmsNormEps = "rms_norm_eps"
            case vocabSize = "vocab_size"
            case ropeTheta = "rope_theta"
            case mropeSection = "mrope_section"
        }
    }

    public struct VisionConfig: Sendable, Codable {
        public let depth: Int
        public let hiddenSize: Int
        public let intermediateSize: Int
        public let numHeads: Int
        public let headDim: Int
        public let outHiddenSize: Int
        public let patchSize: Int
        public let spatialMergeSize: Int
        public let temporalPatchSize: Int
        public let inChannels: Int
        public let numPositionEmbeddings: Int
        public let deepstackActiveIndexes: [Int]

        enum CodingKeys: String, CodingKey {
            case depth
            case hiddenSize = "hidden_size"
            case intermediateSize = "intermediate_size"
            case numHeads = "num_heads"
            case headDim = "head_dim"
            case outHiddenSize = "out_hidden_size"
            case patchSize = "patch_size"
            case spatialMergeSize = "spatial_merge_size"
            case temporalPatchSize = "temporal_patch_size"
            case inChannels = "in_channels"
            case numPositionEmbeddings = "num_position_embeddings"
            case deepstackActiveIndexes = "deepstack_active_indexes"
        }
    }

    public struct AudioConfig: Sendable, Codable {
        public let encoderLayers: Int
        public let dModel: Int
        public let encoderFFNDim: Int
        public let encoderAttentionHeads: Int
        public let headDim: Int
        public let numMelBins: Int
        public let downsampleHiddenSize: Int
        public let outputDim: Int
        public let nWindow: Int
        public let nWindowInfer: Int
        public let maxSourcePositions: Int

        enum CodingKeys: String, CodingKey {
            case encoderLayers = "encoder_layers"
            case dModel = "d_model"
            case encoderFFNDim = "encoder_ffn_dim"
            case encoderAttentionHeads = "encoder_attention_heads"
            case headDim = "head_dim"
            case numMelBins = "num_mel_bins"
            case downsampleHiddenSize = "downsample_hidden_size"
            case outputDim = "output_dim"
            case nWindow = "n_window"
            case nWindowInfer = "n_window_infer"
            case maxSourcePositions = "max_source_positions"
        }
    }

    public struct Manifest: Sendable, Codable {
        public let format: String
        public let sourceRepo: String
        public let sourceRevision: String
        public let recipe: String
        public let towerQuant: String?
        public let groupSize: Int
        public let textConfig: TextConfig
        public let visionConfig: VisionConfig
        public let audioConfig: AudioConfig
        public let tensors: [String: TensorEntry]

        public var resolvedTowerQuant: String { towerQuant ?? "fp16" }

        enum CodingKeys: String, CodingKey {
            case format
            case sourceRepo = "source_repo"
            case sourceRevision = "source_revision"
            case recipe
            case towerQuant = "tower_quant"
            case groupSize = "group_size"
            case textConfig = "text_config"
            case visionConfig = "vision_config"
            case audioConfig = "audio_config"
            case tensors
        }
    }

    public enum StoreError: Error, LocalizedError, Equatable {
        case openFailed(String, Int32)
        case mmapFailed(Int32)
        case invalidMagic(String)
        case corruptArchive(String)
        case unsupportedArchitecture(String)
        case metalBufferFailed
        case missingTensor(String)
        case missingScales(String)
        case unexpectedDtype(tensor: String, got: String, expected: String)

        public var errorDescription: String? {
            switch self {
            case .openFailed(let p, let e): return "Failed to open \(p): errno=\(e)"
            case .mmapFailed(let e): return "mmap failed: errno=\(e)"
            case .invalidMagic(let m): return "Invalid .bidirmetal magic: \(m)"
            case .corruptArchive(let msg): return "Corrupt .bidirmetal archive: \(msg)"
            case .unsupportedArchitecture(let msg): return "Unsupported .bidirmetal model architecture: \(msg)"
            case .metalBufferFailed: return "MTLDevice.makeBuffer(bytesNoCopy:) returned nil"
            case .missingTensor(let k): return "Missing tensor '\(k)' in .bidirmetal"
            case .missingScales(let k): return "Quantized tensor '\(k)' is missing scales_offset in .bidirmetal"
            case .unexpectedDtype(let t, let got, let exp): return "Tensor '\(t)' has dtype '\(got)', expected \(exp)"
            }
        }
    }

    public let manifest: Manifest
    public let buffer: MTLBuffer
    public let fileSize: Int
    public let loadSeconds: Double
    public let hasUInt4Weights: Bool

    private let mappedPtr: UnsafeMutableRawPointer

    public init(url: URL, device: MTLDevice) throws {
        let t0 = ContinuousClock.now
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else { throw StoreError.openFailed(url.path, errno) }
        defer { close(fd) }

        var st = stat()
        guard fstat(fd, &st) == 0 else { throw StoreError.openFailed(url.path, errno) }
        let size = Int(st.st_size)
        guard size >= 32 else {
            throw StoreError.corruptArchive("File too small (\(size) bytes, minimum header is 32 bytes)")
        }

        guard let ptr = mmap(nil, size, PROT_READ, MAP_PRIVATE, fd, 0), ptr != MAP_FAILED else {
            throw StoreError.mmapFailed(errno)
        }
        var shouldUnmap = true
        defer {
            if shouldUnmap {
                munmap(ptr, size)
            }
        }

        let magicBytes = Data(bytes: ptr, count: 8)
        let magic = String(decoding: magicBytes, as: UTF8.self)
        guard magic == "BIDIRM01" else {
            throw StoreError.invalidMagic(magic)
        }

        let headerLen = ptr.load(fromByteOffset: 8, as: UInt64.self)
        let dataOffset = ptr.load(fromByteOffset: 16, as: UInt64.self)
        guard headerLen > 0, headerLen <= UInt64(size - 32) else {
            throw StoreError.corruptArchive("Invalid header_json_len=\(headerLen) for fileSize=\(size)")
        }
        guard dataOffset >= 32 + headerLen, dataOffset <= UInt64(size) else {
            throw StoreError.corruptArchive("Invalid data_offset=\(dataOffset) for headerLen=\(headerLen), fileSize=\(size)")
        }

        let jsonData = Data(bytesNoCopy: ptr.advanced(by: 32), count: Int(headerLen), deallocator: .none)
        let manifest: Manifest
        do {
            manifest = try JSONDecoder().decode(Manifest.self, from: jsonData)
        } catch {
            throw StoreError.corruptArchive("Failed to decode JSON manifest: \(error.localizedDescription)")
        }

        try Self.validateManifest(manifest, fileSize: size)

        guard let mtlBuf = device.makeBuffer(
            bytesNoCopy: ptr,
            length: size,
            options: [.storageModeShared],
            deallocator: nil
        ) else {
            throw StoreError.metalBufferFailed
        }

        shouldUnmap = false
        self.mappedPtr = ptr
        self.fileSize = size
        self.manifest = manifest
        self.buffer = mtlBuf
        self.hasUInt4Weights = manifest.tensors.values.contains { $0.dtype == "uint4_g32" }
        let d = ContinuousClock.now - t0
        self.loadSeconds = Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18
    }

    private static func validateManifest(_ m: Manifest, fileSize: Int) throws {
        guard m.format == "BIDIRM01" else {
            throw StoreError.corruptArchive("Manifest format '\(m.format)' != BIDIRM01")
        }
        guard m.groupSize == 32 else {
            throw StoreError.unsupportedArchitecture("group_size=\(m.groupSize) (engine requires 32)")
        }
        let tc = m.textConfig
        guard tc.hiddenSize == 2048, tc.intermediateSize == 6144,
              tc.numAttentionHeads == 16, tc.numKeyValueHeads == 8, tc.headDim == 128,
              tc.numHiddenLayers > 0, tc.vocabSize > 0
        else {
            throw StoreError.unsupportedArchitecture(
                "text_config (H=\(tc.hiddenSize), inter=\(tc.intermediateSize), Q=\(tc.numAttentionHeads), KV=\(tc.numKeyValueHeads), D=\(tc.headDim)) does not match BidirLM-Omni-2.5B kernel contract"
            )
        }
        let vc = m.visionConfig
        guard vc.hiddenSize == 1024, vc.intermediateSize == 4096, vc.numHeads == 16, vc.headDim == 64,
              vc.outHiddenSize == 2048, vc.patchSize == 16, vc.spatialMergeSize == 2
        else {
            throw StoreError.unsupportedArchitecture("vision_config does not match Qwen3-VL ViT kernel contract")
        }
        let ac = m.audioConfig
        guard ac.dModel == 1024, ac.encoderFFNDim == 4096, ac.encoderAttentionHeads == 16, ac.headDim == 64,
              ac.numMelBins == 128, ac.downsampleHiddenSize == 480, ac.outputDim == 2048
        else {
            throw StoreError.unsupportedArchitecture("audio_config does not match BidirLM-Omni Audio kernel contract")
        }

        for (name, e) in m.tensors {
            guard e.offset >= 0, e.bytes >= 0, e.offset <= fileSize, e.bytes <= fileSize - e.offset else {
                throw StoreError.corruptArchive("Tensor '\(name)' payload [\(e.offset)..<\(e.offset + e.bytes)) exceeds fileSize=\(fileSize)")
            }
            if let sOff = e.scalesOffset {
                guard let sBytes = e.scalesBytes, sOff >= 0, sBytes >= 0, sOff <= fileSize, sBytes <= fileSize - sOff else {
                    throw StoreError.corruptArchive("Tensor '\(name)' scales range out of bounds (fileSize=\(fileSize))")
                }
            }
        }
    }

    deinit {
        munmap(mappedPtr, fileSize)
    }

    public func tensor(_ name: String) throws -> TensorEntry {
        guard let e = manifest.tensors[name] else {
            throw StoreError.missingTensor(name)
        }
        return e
    }

    public func quantTensor(_ name: String) throws -> QuantWeight {
        let e = try tensor(name)
        guard let sOff = e.scalesOffset else {
            throw StoreError.missingScales(name)
        }
        switch e.dtype {
        case "int8_g32":
            return QuantWeight(qOff: e.offset, sOff: sOff, isUInt4: false)
        case "uint4_g32":
            return QuantWeight(qOff: e.offset, sOff: sOff, isUInt4: true)
        default:
            throw StoreError.unexpectedDtype(tensor: name, got: e.dtype, expected: "int8_g32 or uint4_g32")
        }
    }

    public func towerWeight(_ name: String) throws -> TowerWeight {
        let e = try tensor(name)
        switch e.dtype {
        case "fp16":
            return .fp16(offset: e.offset)
        case "int8_g32":
            guard let sOff = e.scalesOffset else {
                throw StoreError.missingScales(name)
            }
            return .int8G32(qOff: e.offset, sOff: sOff)
        default:
            throw StoreError.unexpectedDtype(tensor: name, got: e.dtype, expected: "fp16 or int8_g32")
        }
    }
}
