import Foundation
import Metal

/// Zero-allocation, memory-aliased GPU scratch arena for BidirLM-Omni's 28-layer bidirectional backbone.
///
/// Footprint for text-only inference:
///   - ~18.5 MiB on 8 GB Macs (`initialMaxSeq = 512`)
///   - ~36.8 MiB on 16–32 GB Macs (`initialMaxSeq = 1024`)
/// Auto-grows safely (throwing on OOM) and supports `trimMemory()` to reclaim transient peak growth.
public final class MetalScratchArena: @unchecked Sendable {
    public struct BufferSlice: @unchecked Sendable {
        public let buffer: MTLBuffer
        public let offset: Int
        public init(buffer: MTLBuffer, offset: Int = 0) {
            self.buffer = buffer
            self.offset = offset
        }
    }

    public let device: MTLDevice
    public let initialMaxSeq: Int
    public let initialMaxBatch: Int
    public private(set) var maxSeq: Int
    public private(set) var maxBatch: Int
    public private(set) var maxTiles: Int

    // Host-shared tiny I/O staging buffers
    public private(set) var inputIds: MTLBuffer
    public private(set) var imgMap: MTLBuffer
    public private(set) var audMap: MTLBuffer
    public private(set) var ropeCos: MTLBuffer       // [S, 128] half
    public private(set) var ropeSin: MTLBuffer       // [S, 128] half
    public private(set) var tileDescs: MTLBuffer     // [maxTiles] VarlenTileDesc
    public private(set) var segStarts: MTLBuffer     // [maxBatch] UInt32
    public private(set) var segEnds: MTLBuffer       // [maxBatch] UInt32
    public private(set) var pooledOutFP32: MTLBuffer // [maxBatch, 2048] float
    public let dummyHalf: MTLBuffer                  // 256 B placeholder when image/audio unused

    // Lazily grown multimodal concat buffers (for >1 image or >1 audio in a single call/batch)
    public var multiImgConcat: MTLBuffer
    public var multiDS0Concat: MTLBuffer
    public var multiDS1Concat: MTLBuffer
    public var multiAudConcat: MTLBuffer

    // Always-live core activation buffers (H = 2048)
    public private(set) var resid: MTLBuffer         // [S, 2048] half
    public private(set) var normed: MTLBuffer        // [S, 2048] half
    public private(set) var blockDelta: MTLBuffer    // [S, 2048] half (shared by attn o_proj & mlp down_proj)

    // Single 256-byte-aligned private workspace aliased between Attention and MLP subblocks
    public private(set) var workspace: MTLBuffer
    public private(set) var attnQkv: BufferSlice
    public private(set) var attnQ: BufferSlice
    public private(set) var attnK: BufferSlice
    public private(set) var attnV: BufferSlice
    public private(set) var attnOut: BufferSlice
    public private(set) var mlpMid: BufferSlice

    private static func align256(_ n: Int) -> Int {
        (max(n, 256) + 255) & ~255
    }

    private static func buildWorkspace(device: MTLDevice, S: Int) throws -> (
        buf: MTLBuffer, qOff: Int, kOff: Int, vOff: Int, outOff: Int
    ) {
        var a = 0
        func alloc(_ bytes: Int) -> Int { let off = a; a += align256(bytes); return off }
        _ = alloc(S * 4096 * 2) // attnQkv @ 0
        let qOff = alloc(S * 16 * 128 * 2)
        let kOff = alloc(S * 8 * 128 * 2)
        let vOff = alloc(S * 8 * 128 * 2)
        let outOff = alloc(S * 2048 * 2)
        let attnTotal = a

        let mlpTotal = align256(S * 6144 * 2)
        let total = max(attnTotal, mlpTotal)
        let buf = try MetalPipelineLibrary.makeBufferChecked(
            device: device, length: total, options: .storageModePrivate, label: "backbone.workspace"
        )
        return (buf, qOff, kOff, vOff, outOff)
    }

    public init(device: MTLDevice, initialMaxSeq: Int = 1024, initialMaxBatch: Int = 64) throws {
        self.device = device
        self.initialMaxSeq = initialMaxSeq
        self.initialMaxBatch = initialMaxBatch
        self.maxSeq = initialMaxSeq
        self.maxBatch = initialMaxBatch
        self.maxTiles = max(initialMaxBatch, (initialMaxSeq + 31) / 32 + initialMaxBatch)

        func priv(_ bytes: Int, _ label: String) throws -> MTLBuffer {
            try MetalPipelineLibrary.makeBufferChecked(device: device, length: bytes, options: .storageModePrivate, label: label)
        }
        func shared(_ bytes: Int, _ label: String) throws -> MTLBuffer {
            try MetalPipelineLibrary.makeBufferChecked(device: device, length: bytes, options: .storageModeShared, label: label)
        }

        let S = initialMaxSeq
        self.inputIds = try shared(S * 4, "backbone.inputIds")
        self.imgMap = try shared(S * 4, "backbone.imgMap")
        self.audMap = try shared(S * 4, "backbone.audMap")
        self.ropeCos = try shared(S * 128 * 2, "backbone.ropeCos")
        self.ropeSin = try shared(S * 128 * 2, "backbone.ropeSin")
        self.tileDescs = try shared(self.maxTiles * MemoryLayout<VarlenTileDesc>.stride, "backbone.tileDescs")
        self.segStarts = try shared(initialMaxBatch * 4, "backbone.segStarts")
        self.segEnds = try shared(initialMaxBatch * 4, "backbone.segEnds")
        self.pooledOutFP32 = try shared(initialMaxBatch * 2048 * 4, "backbone.pooledOutFP32")
        self.dummyHalf = try priv(256, "backbone.dummyHalf")

        self.multiImgConcat = try priv(256, "backbone.multiImgConcat")
        self.multiDS0Concat = try priv(256, "backbone.multiDS0Concat")
        self.multiDS1Concat = try priv(256, "backbone.multiDS1Concat")
        self.multiAudConcat = try priv(256, "backbone.multiAudConcat")

        self.resid = try priv(S * 2048 * 2, "backbone.resid")
        self.normed = try priv(S * 2048 * 2, "backbone.normed")
        self.blockDelta = try priv(S * 2048 * 2, "backbone.blockDelta")

        let ws = try Self.buildWorkspace(device: device, S: S)
        self.workspace = ws.buf
        self.attnQkv = BufferSlice(buffer: ws.buf, offset: 0)
        self.attnQ = BufferSlice(buffer: ws.buf, offset: ws.qOff)
        self.attnK = BufferSlice(buffer: ws.buf, offset: ws.kOff)
        self.attnV = BufferSlice(buffer: ws.buf, offset: ws.vOff)
        self.attnOut = BufferSlice(buffer: ws.buf, offset: ws.outOff)
        self.mlpMid = BufferSlice(buffer: ws.buf, offset: 0)
    }

    private func allocateSeqBuffers(S: Int) throws {
        func priv(_ bytes: Int, _ label: String) throws -> MTLBuffer {
            try MetalPipelineLibrary.makeBufferChecked(device: device, length: bytes, options: .storageModePrivate, label: label)
        }
        func shared(_ bytes: Int, _ label: String) throws -> MTLBuffer {
            try MetalPipelineLibrary.makeBufferChecked(device: device, length: bytes, options: .storageModeShared, label: label)
        }
        let newInputIds = try shared(S * 4, "backbone.inputIds")
        let newImgMap = try shared(S * 4, "backbone.imgMap")
        let newAudMap = try shared(S * 4, "backbone.audMap")
        let newRopeCos = try shared(S * 128 * 2, "backbone.ropeCos")
        let newRopeSin = try shared(S * 128 * 2, "backbone.ropeSin")
        let newResid = try priv(S * 2048 * 2, "backbone.resid")
        let newNormed = try priv(S * 2048 * 2, "backbone.normed")
        let newBlockDelta = try priv(S * 2048 * 2, "backbone.blockDelta")
        let ws = try Self.buildWorkspace(device: device, S: S)

        self.maxSeq = S
        self.inputIds = newInputIds
        self.imgMap = newImgMap
        self.audMap = newAudMap
        self.ropeCos = newRopeCos
        self.ropeSin = newRopeSin
        self.resid = newResid
        self.normed = newNormed
        self.blockDelta = newBlockDelta
        self.workspace = ws.buf
        self.attnQkv = BufferSlice(buffer: ws.buf, offset: 0)
        self.attnQ = BufferSlice(buffer: ws.buf, offset: ws.qOff)
        self.attnK = BufferSlice(buffer: ws.buf, offset: ws.kOff)
        self.attnV = BufferSlice(buffer: ws.buf, offset: ws.vOff)
        self.attnOut = BufferSlice(buffer: ws.buf, offset: ws.outOff)
        self.mlpMid = BufferSlice(buffer: ws.buf, offset: 0)
    }

    public func ensureSeqCapacity(_ needed: Int) throws {
        guard needed > maxSeq else { return }
        let S = max(needed, maxSeq * 2)
        try allocateSeqBuffers(S: S)
    }

    public func ensureBatchAndTileCapacity(batch: Int, tiles: Int) throws {
        if batch > maxBatch {
            let B = max(batch, maxBatch * 2)
            let newStarts = try MetalPipelineLibrary.makeBufferChecked(device: device, length: B * 4, options: .storageModeShared, label: "backbone.segStarts")
            let newEnds = try MetalPipelineLibrary.makeBufferChecked(device: device, length: B * 4, options: .storageModeShared, label: "backbone.segEnds")
            let newPooled = try MetalPipelineLibrary.makeBufferChecked(device: device, length: B * 2048 * 4, options: .storageModeShared, label: "backbone.pooledOutFP32")
            self.maxBatch = B
            self.segStarts = newStarts
            self.segEnds = newEnds
            self.pooledOutFP32 = newPooled
        }
        if tiles > maxTiles {
            let T = max(tiles, maxTiles * 2)
            self.tileDescs = try MetalPipelineLibrary.makeBufferChecked(
                device: device, length: T * MemoryLayout<VarlenTileDesc>.stride,
                options: .storageModeShared, label: "backbone.tileDescs"
            )
            self.maxTiles = T
        }
    }

    /// Shrink oversized backbone scratch and multi-modal concat buffers back to initial baseline capacities.
    public func trimMemory() throws {
        if maxSeq > initialMaxSeq {
            try allocateSeqBuffers(S: initialMaxSeq)
        }
        if maxBatch > initialMaxBatch {
            let B = initialMaxBatch
            self.segStarts = try MetalPipelineLibrary.makeBufferChecked(device: device, length: B * 4, options: .storageModeShared, label: "backbone.segStarts")
            self.segEnds = try MetalPipelineLibrary.makeBufferChecked(device: device, length: B * 4, options: .storageModeShared, label: "backbone.segEnds")
            self.pooledOutFP32 = try MetalPipelineLibrary.makeBufferChecked(device: device, length: B * 2048 * 4, options: .storageModeShared, label: "backbone.pooledOutFP32")
            self.maxBatch = B
        }
        let initTiles = max(initialMaxBatch, (initialMaxSeq + 31) / 32 + initialMaxBatch)
        if maxTiles > initTiles {
            self.tileDescs = try MetalPipelineLibrary.makeBufferChecked(
                device: device, length: initTiles * MemoryLayout<VarlenTileDesc>.stride,
                options: .storageModeShared, label: "backbone.tileDescs"
            )
            self.maxTiles = initTiles
        }
        if multiImgConcat.length > 256 {
            self.multiImgConcat = try MetalPipelineLibrary.makeBufferChecked(device: device, length: 256, options: .storageModePrivate, label: "backbone.multiImgConcat")
            self.multiDS0Concat = try MetalPipelineLibrary.makeBufferChecked(device: device, length: 256, options: .storageModePrivate, label: "backbone.multiDS0Concat")
            self.multiDS1Concat = try MetalPipelineLibrary.makeBufferChecked(device: device, length: 256, options: .storageModePrivate, label: "backbone.multiDS1Concat")
        }
        if multiAudConcat.length > 256 {
            self.multiAudConcat = try MetalPipelineLibrary.makeBufferChecked(device: device, length: 256, options: .storageModePrivate, label: "backbone.multiAudConcat")
        }
    }

    public var totalAllocatedBytes: Int {
        let bufs: [MTLBuffer] = [
            inputIds, imgMap, audMap, ropeCos, ropeSin, tileDescs, segStarts, segEnds,
            pooledOutFP32, dummyHalf, multiImgConcat, multiDS0Concat, multiDS1Concat,
            multiAudConcat, resid, normed, blockDelta, workspace
        ]
        return bufs.reduce(0) { $0 + $1.length }
    }
}
