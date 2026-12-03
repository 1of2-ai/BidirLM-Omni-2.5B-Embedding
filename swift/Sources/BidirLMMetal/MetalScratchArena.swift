import Foundation
import Metal

/// Zero-allocation, memory-aliased GPU scratch arena for BidirLM-Omni's 28-layer bidirectional backbone.
///
/// Footprint for text-only inference:
///   - ~18.5 MiB on 8 GB Macs (`initialMaxSeq = 512`)
///   - ~36.8 MiB on 16–32 GB Macs (`initialMaxSeq = 1024`)
/// Auto-grows cleanly for long contexts or large packed batches.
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
    public private(set) var blockDelta: MTLBuffer    // [S, 2048] half (shared by attn o_proj & mlp down_proj!)

    // Single 256-byte-aligned private workspace aliased between Attention and MLP subblocks!
    public private(set) var workspace: MTLBuffer
    // Attention views: qkv [S, 4096], Q [16, S, 128], K [8, S, 128], V [8, S, 128], attnOut [S, 2048]
    public private(set) var attnQkv: BufferSlice
    public private(set) var attnQ: BufferSlice
    public private(set) var attnK: BufferSlice
    public private(set) var attnV: BufferSlice
    public private(set) var attnOut: BufferSlice
    // MLP view: mlpMid [S, 6144] half @ offset 0
    public private(set) var mlpMid: BufferSlice

    private static func align256(_ n: Int) -> Int {
        (max(n, 256) + 255) & ~255
    }

    private static func buildWorkspace(device: MTLDevice, S: Int) -> (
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
        let buf = device.makeBuffer(length: total, options: .storageModePrivate)!
        return (buf, qOff, kOff, vOff, outOff)
    }

    public init(device: MTLDevice, initialMaxSeq: Int = 1024, initialMaxBatch: Int = 64) {
        self.device = device
        self.maxSeq = initialMaxSeq
        self.maxBatch = initialMaxBatch
        self.maxTiles = max(initialMaxBatch, (initialMaxSeq + 31) / 32 + initialMaxBatch)

        func priv(_ bytes: Int) -> MTLBuffer {
            device.makeBuffer(length: max(bytes, 256), options: .storageModePrivate)!
        }
        func shared(_ bytes: Int) -> MTLBuffer {
            device.makeBuffer(length: max(bytes, 256), options: .storageModeShared)!
        }

        let S = initialMaxSeq
        self.inputIds = shared(S * 4)
        self.imgMap = shared(S * 4)
        self.audMap = shared(S * 4)
        self.ropeCos = shared(S * 128 * 2)
        self.ropeSin = shared(S * 128 * 2)
        self.tileDescs = shared(self.maxTiles * MemoryLayout<VarlenTileDesc>.stride)
        self.segStarts = shared(initialMaxBatch * 4)
        self.segEnds = shared(initialMaxBatch * 4)
        self.pooledOutFP32 = shared(initialMaxBatch * 2048 * 4)
        self.dummyHalf = priv(256)

        self.multiImgConcat = priv(256)
        self.multiDS0Concat = priv(256)
        self.multiDS1Concat = priv(256)
        self.multiAudConcat = priv(256)

        self.resid = priv(S * 2048 * 2)
        self.normed = priv(S * 2048 * 2)
        self.blockDelta = priv(S * 2048 * 2)

        let ws = Self.buildWorkspace(device: device, S: S)
        self.workspace = ws.buf
        self.attnQkv = BufferSlice(buffer: ws.buf, offset: 0)
        self.attnQ = BufferSlice(buffer: ws.buf, offset: ws.qOff)
        self.attnK = BufferSlice(buffer: ws.buf, offset: ws.kOff)
        self.attnV = BufferSlice(buffer: ws.buf, offset: ws.vOff)
        self.attnOut = BufferSlice(buffer: ws.buf, offset: ws.outOff)
        self.mlpMid = BufferSlice(buffer: ws.buf, offset: 0)
    }

    public func ensureSeqCapacity(_ needed: Int) {
        guard needed > maxSeq else { return }
        let S = max(needed, maxSeq * 2)
        self.maxSeq = S
        func priv(_ bytes: Int) -> MTLBuffer {
            device.makeBuffer(length: max(bytes, 256), options: .storageModePrivate)!
        }
        func shared(_ bytes: Int) -> MTLBuffer {
            device.makeBuffer(length: max(bytes, 256), options: .storageModeShared)!
        }
        self.inputIds = shared(S * 4)
        self.imgMap = shared(S * 4)
        self.audMap = shared(S * 4)
        self.ropeCos = shared(S * 128 * 2)
        self.ropeSin = shared(S * 128 * 2)
        self.resid = priv(S * 2048 * 2)
        self.normed = priv(S * 2048 * 2)
        self.blockDelta = priv(S * 2048 * 2)

        let ws = Self.buildWorkspace(device: device, S: S)
        self.workspace = ws.buf
        self.attnQkv = BufferSlice(buffer: ws.buf, offset: 0)
        self.attnQ = BufferSlice(buffer: ws.buf, offset: ws.qOff)
        self.attnK = BufferSlice(buffer: ws.buf, offset: ws.kOff)
        self.attnV = BufferSlice(buffer: ws.buf, offset: ws.vOff)
        self.attnOut = BufferSlice(buffer: ws.buf, offset: ws.outOff)
        self.mlpMid = BufferSlice(buffer: ws.buf, offset: 0)
    }

    public func ensureBatchAndTileCapacity(batch: Int, tiles: Int) {
        if batch > maxBatch {
            let B = max(batch, maxBatch * 2)
            self.maxBatch = B
            self.segStarts = device.makeBuffer(length: max(B * 4, 256), options: .storageModeShared)!
            self.segEnds = device.makeBuffer(length: max(B * 4, 256), options: .storageModeShared)!
            self.pooledOutFP32 = device.makeBuffer(length: max(B * 2048 * 4, 256), options: .storageModeShared)!
        }
        if tiles > maxTiles {
            let T = max(tiles, maxTiles * 2)
            self.maxTiles = T
            self.tileDescs = device.makeBuffer(length: max(T * MemoryLayout<VarlenTileDesc>.stride, 256), options: .storageModeShared)!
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
