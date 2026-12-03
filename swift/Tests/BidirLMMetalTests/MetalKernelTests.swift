import BidirLMHost
import BidirLMMetal
import Foundation
import Metal
import XCTest

final class MetalKernelTests: XCTestCase {
    private static var repoRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // BidirLMMetalTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // swift
            .deletingLastPathComponent() // repo root
    }

    private static var q8WeightsURL: URL {
        repoRoot.appendingPathComponent("exports/metal/bidirlm_omni_2.5b_q8.bidirmetal")
    }

    private static var compactWeightsURL: URL {
        repoRoot.appendingPathComponent("exports/metal/bidirlm_omni_2.5b_q4_compact.bidirmetal")
    }

    private static var tokenizerURL: URL {
        repoRoot.appendingPathComponent("models/bidirlm-omni-2.5b-embedding/tokenizer.json")
    }

    func testDeviceProfileAndPresets() throws {
        let dev = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let detected = try MetalDeviceProfile.detect(device: dev)
        XCTAssertTrue(detected.workingSetGiB > 0)

        let m1 = MetalDeviceProfile.preset(.m1Base)
        XCTAssertEqual(m1.tier, .legacyStaticReg)
        XCTAssertTrue(m1.useLowRegFallback)
        XCTAssertEqual(m1.defaultInitialMaxSeq, 512)
        XCTAssertEqual(m1.qmvMaxM, 4)

        let m5 = MetalDeviceProfile.preset(.m5Max)
        XCTAssertEqual(m5.tier, .neuralAccelerator)
        XCTAssertTrue(m5.useNAXKernels)
        XCTAssertTrue(m5.useNativeQuantMPP)
        XCTAssertEqual(m5.qmvMaxM, 8)

        let m5Tiled = MetalDeviceProfile.preset(.m5Max, naxMode: .tiled)
        XCTAssertFalse(m5Tiled.useNativeQuantMPP)
    }

    func testMemoryBudgetTextOnlyAndLazyTowers() throws {
        let dev = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let arena512 = MetalScratchArena(device: dev, initialMaxSeq: 512)
        let arena1024 = MetalScratchArena(device: dev, initialMaxSeq: 1024)
        XCTAssertLessThan(arena512.totalAllocatedBytes, 25 * 1024 * 1024, "8 GB Mac S=512 scratch should stay < 25 MiB")
        XCTAssertLessThan(arena1024.totalAllocatedBytes, 45 * 1024 * 1024, "16 GB Mac S=1024 scratch should stay < 45 MiB")

        try XCTSkipUnless(FileManager.default.fileExists(atPath: Self.q8WeightsURL.path))
        let emb = try BidirLMMetalEmbedder(
            bundleDir: Self.repoRoot,
            weightsURL: Self.q8WeightsURL,
            tokenizerURL: Self.tokenizerURL
        )
        XCTAssertEqual(emb.visionEncoder.allocatedScratchBytes, 0, "Vision scratch must be 0 B until first image encode")
        XCTAssertEqual(emb.audioEncoder.allocatedScratchBytes, 0, "Audio scratch must be 0 B until first audio encode")
        _ = try emb.embedText("Text-only query should never allocate vision or audio scratch.")
        XCTAssertEqual(emb.visionEncoder.allocatedScratchBytes, 0)
        XCTAssertEqual(emb.audioEncoder.allocatedScratchBytes, 0)
    }

    func testQuantMatMulInt8AndUInt4AndNAXVsCPU() throws {
        let dev = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let queue = try XCTUnwrap(dev.makeCommandQueue())
        let pso = try MetalPipelineLibrary(device: dev)

        let M = 70, N = 128, K = 128
        let nGroups = K / 32

        // Deterministic FP16 input A [M, K]
        var aF = [Float](repeating: 0, count: M * K)
        var aH = [Float16](repeating: 0, count: M * K)
        for i in 0..<(M * K) {
            let v = Float(sin(Double(i) * 0.13) * 0.5)
            aH[i] = Float16(v)
            aF[i] = Float(aH[i])
        }

        // Int8_g32 weights + scales
        var wq8 = [Int8](repeating: 0, count: N * K)
        var sc8 = [Float16](repeating: 0, count: N * nGroups)
        var wRef8 = [Float](repeating: 0, count: N * K)
        for n in 0..<N {
            for g in 0..<nGroups {
                let s = Float16(0.01 + 0.002 * Double((n + g) % 7))
                sc8[n * nGroups + g] = s
                for i in 0..<32 {
                    let q = Int8(((n * 7 + g * 13 + i * 5) % 240) - 120)
                    wq8[n * K + g * 32 + i] = q
                    wRef8[n * K + g * 32 + i] = Float(Float16(q) * s)
                }
            }
        }

        // UInt4_g32 packed weights + half2(scale, min)
        var wq4 = [UInt8](repeating: 0, count: N * (K / 2))
        var sm4 = [Float16](repeating: 0, count: N * nGroups * 2)
        var wRef4 = [Float](repeating: 0, count: N * K)
        for n in 0..<N {
            for g in 0..<nGroups {
                let s = Float16(0.05 + 0.01 * Double((n + g) % 5))
                let mn = Float16(-0.35 + 0.05 * Double((n * 3 + g) % 4))
                sm4[(n * nGroups + g) * 2] = s
                sm4[(n * nGroups + g) * 2 + 1] = mn
                for i in 0..<16 {
                    let q0 = UInt8((n + g + i * 3) & 15)
                    let q1 = UInt8((n * 5 + g + i * 7) & 15)
                    wq4[n * (K / 2) + g * 16 + i] = q0 | (q1 << 4)
                    wRef4[n * K + g * 32 + i * 2] = Float(Float16(q0) * s + mn)
                    wRef4[n * K + g * 32 + i * 2 + 1] = Float(Float16(q1) * s + mn)
                }
            }
        }

        func cpuMatMul(_ A: [Float], _ W: [Float]) -> [Float] {
            var out = [Float](repeating: 0, count: M * N)
            for m in 0..<M {
                for n in 0..<N {
                    var s: Float = 0
                    for k in 0..<K { s += A[m * K + k] * W[n * K + k] }
                    out[m * N + n] = s
                }
            }
            return out
        }
        let ref8 = cpuMatMul(aF, wRef8)
        let ref4 = cpuMatMul(aF, wRef4)

        let aBuf = dev.makeBuffer(bytes: aH, length: aH.count * 2, options: .storageModeShared)!
        let w8Buf = dev.makeBuffer(bytes: wq8, length: wq8.count, options: .storageModeShared)!
        let s8Buf = dev.makeBuffer(bytes: sc8, length: sc8.count * 2, options: .storageModeShared)!
        let w4Buf = dev.makeBuffer(bytes: wq4, length: wq4.count, options: .storageModeShared)!
        let s4Buf = dev.makeBuffer(bytes: sm4, length: sm4.count * 2, options: .storageModeShared)!
        let outBuf = dev.makeBuffer(length: M * N * 2, options: .storageModeShared)!
        let dummy = dev.makeBuffer(length: 256, options: .storageModeShared)!

        func runAndCheck(_ pipe: MTLComputePipelineState, _ wBuf: MTLBuffer, _ sBuf: MTLBuffer, _ bm: Int, _ isQmv: Bool, _ ref: [Float], _ label: String) throws {
            var qp = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: 0)
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
            enc.setComputePipelineState(pipe)
            enc.setBuffer(aBuf, offset: 0, index: 0)
            enc.setBuffer(wBuf, offset: 0, index: 1)
            enc.setBuffer(sBuf, offset: 0, index: 2)
            enc.setBuffer(dummy, offset: 0, index: 3)
            enc.setBuffer(outBuf, offset: 0, index: 4)
            enc.setBytes(&qp, length: MemoryLayout<QmmParams>.size, index: 5)
            if isQmv {
                enc.dispatchThreadgroups(MTLSize(width: (N + 7) / 8, height: M, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else {
                enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + bm - 1) / bm, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()

            let ptr = outBuf.contents().bindMemory(to: Float16.self, capacity: M * N)
            var maxErr: Float = 0
            for i in 0..<(M * N) { maxErr = max(maxErr, abs(Float(ptr[i]) - ref[i])) }
            XCTAssertLessThan(maxErr, 2e-2, "\(label) maxErr=\(maxErr)")
        }

        try runAndCheck(pso.qmmInt8G32, w8Buf, s8Buf, 64, false, ref8, "qmm_int8_g32")
        try runAndCheck(pso.qmmInt8G32M32, w8Buf, s8Buf, 32, false, ref8, "qmm_int8_g32_m32")
        try runAndCheck(pso.qmmInt8G32M16, w8Buf, s8Buf, 16, false, ref8, "qmm_int8_g32_m16")
        try runAndCheck(pso.qmmInt8G32NAX, w8Buf, s8Buf, 64, false, ref8, "qmm_int8_g32_nax")
        try runAndCheck(pso.qmvInt8G32, w8Buf, s8Buf, 1, true, ref8, "qmv_int8_g32")

        try runAndCheck(pso.qmmUInt4G32, w4Buf, s4Buf, 64, false, ref4, "qmm_uint4_g32")
        try runAndCheck(pso.qmmUInt4G32M32, w4Buf, s4Buf, 32, false, ref4, "qmm_uint4_g32_m32")
        try runAndCheck(pso.qmmUInt4G32NAX, w4Buf, s4Buf, 64, false, ref4, "qmm_uint4_g32_nax")
        try runAndCheck(pso.qmvUInt4G32, w4Buf, s4Buf, 1, true, ref4, "qmv_uint4_g32")
    }

    func testBackbonePackedVarlenFlashAttention2NoLeakage() throws {
        let dev = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let queue = try XCTUnwrap(dev.makeCommandQueue())
        let pso = try MetalPipelineLibrary(device: dev)

        // 3 packed segments of heterogeneous lengths: 19, 76, 45 -> total S = 140
        let segments = [(0, 19), (19, 95), (95, 140)]
        let S = 140
        let D = 128

        var qH = [Float16](repeating: 0, count: 16 * S * D)
        var kH = [Float16](repeating: 0, count: 8 * S * D)
        var vH = [Float16](repeating: 0, count: 8 * S * D)
        for i in 0..<qH.count { qH[i] = Float16(sin(Double(i) * 0.07) * 0.4) }
        for i in 0..<kH.count { kH[i] = Float16(cos(Double(i) * 0.11) * 0.4) }
        for i in 0..<vH.count { vH[i] = Float16(sin(Double(i) * 0.17) * 0.5) }

        let tiles = VarlenTileDesc.build(segments: segments, blockRows: 32)
        let qBuf = dev.makeBuffer(bytes: qH, length: qH.count * 2, options: .storageModeShared)!
        let kBuf = dev.makeBuffer(bytes: kH, length: kH.count * 2, options: .storageModeShared)!
        let vBuf = dev.makeBuffer(bytes: vH, length: vH.count * 2, options: .storageModeShared)!
        let tBuf = dev.makeBuffer(bytes: tiles, length: tiles.count * MemoryLayout<VarlenTileDesc>.stride, options: .storageModeShared)!
        let outBuf = dev.makeBuffer(length: S * 2048 * 2, options: .storageModeShared)!

        var ap = BackboneAttnParams(S: UInt32(S), numTiles: UInt32(tiles.count), rmsEps: 1e-6)
        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        enc.setComputePipelineState(pso.flashAttn2BidirBackbone)
        enc.setBuffer(qBuf, offset: 0, index: 0)
        enc.setBuffer(kBuf, offset: 0, index: 1)
        enc.setBuffer(vBuf, offset: 0, index: 2)
        enc.setBuffer(tBuf, offset: 0, index: 3)
        enc.setBuffer(outBuf, offset: 0, index: 4)
        enc.setBytes(&ap, length: MemoryLayout<BackboneAttnParams>.size, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: tiles.count, height: 16, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        let outPtr = outBuf.contents().bindMemory(to: Float16.self, capacity: S * 2048)
        let scale = 1.0 / sqrt(Double(D))
        var maxErr: Double = 0
        // Spot-check all 3 segments across multiple heads
        for (s0, s1) in segments {
            for qh in [0, 7, 15] {
                let kvh = qh >> 1
                for qPos in [s0, (s0 + s1) / 2, s1 - 1] {
                    var scores = [Double](repeating: 0, count: s1 - s0)
                    var mVal = -Double.greatestFiniteMagnitude
                    for kPos in s0..<s1 {
                        var dot: Double = 0
                        for d in 0..<D {
                            dot += Double(qH[(qh * S + qPos) * D + d]) * Double(kH[(kvh * S + kPos) * D + d])
                        }
                        let sc = dot * scale
                        scores[kPos - s0] = sc
                        mVal = max(mVal, sc)
                    }
                    var sumExp: Double = 0
                    for i in 0..<scores.count {
                        scores[i] = exp(scores[i] - mVal)
                        sumExp += scores[i]
                    }
                    for d in 0..<D {
                        var ref: Double = 0
                        for kPos in s0..<s1 {
                            ref += (scores[kPos - s0] / sumExp) * Double(vH[(kvh * S + kPos) * D + d])
                        }
                        let got = Double(outPtr[qPos * 2048 + qh * D + d])
                        maxErr = max(maxErr, abs(got - ref))
                    }
                }
            }
        }
        XCTAssertLessThan(maxErr, 2e-3, "Packed varlen FA2 maxErr=\(maxErr)")
    }

    func testCrossChipProfilesAndPackedBatchParityEndToEnd() throws {
        try XCTSkipUnless(FileManager.default.fileExists(atPath: Self.q8WeightsURL.path))
        try XCTSkipUnless(FileManager.default.fileExists(atPath: Self.tokenizerURL.path))

        let embM4 = try BidirLMMetalEmbedder(
            bundleDir: Self.repoRoot, weightsURL: Self.q8WeightsURL, tokenizerURL: Self.tokenizerURL,
            profileOverride: .preset(.m4Max)
        )
        let embM1 = try BidirLMMetalEmbedder(
            bundleDir: Self.repoRoot, weightsURL: Self.q8WeightsURL, tokenizerURL: Self.tokenizerURL,
            profileOverride: .preset(.m1Base)
        )
        let embM5 = try BidirLMMetalEmbedder(
            bundleDir: Self.repoRoot, weightsURL: Self.q8WeightsURL, tokenizerURL: Self.tokenizerURL,
            profileOverride: .preset(.m5Max, naxMode: .native)
        )

        let q1 = "An image with a red background."
        let q2 = "A deep bass sound."
        let rM4 = try embM4.embedText(q1)
        let rM1 = try embM1.embedText(q1)
        let rM5 = try embM5.embedText(q1)

        XCTAssertGreaterThan(BidirLMMetalEmbedder.cosineSimilarity(rM4.embedding, rM1.embedding), 0.99995)
        XCTAssertGreaterThan(BidirLMMetalEmbedder.cosineSimilarity(rM4.embedding, rM5.embedding), 0.99995)

        // Repeat bit-equality
        let rM4Rep = try embM4.embedText(q1)
        XCTAssertEqual(rM4.embedding, rM4Rep.embedding, "Repeated inference must be bit-identical")

        // Packed batch vs single-item parity
        let r2Single = try embM4.embedText(q2)
        let batch = try embM4.embedBatch([.text(q1), .text(q2)])
        XCTAssertGreaterThan(BidirLMMetalEmbedder.cosineSimilarity(rM4.embedding, batch[0].embedding), 0.9999)
        XCTAssertGreaterThan(BidirLMMetalEmbedder.cosineSimilarity(r2Single.embedding, batch[1].embedding), 0.9999)
    }

    func testCompactProfileEndToEndCrossModalProbe() throws {
        try XCTSkipUnless(FileManager.default.fileExists(atPath: Self.compactWeightsURL.path))
        try XCTSkipUnless(FileManager.default.fileExists(atPath: Self.tokenizerURL.path))

        let emb = try BidirLMMetalEmbedder(
            bundleDir: Self.repoRoot, weightsURL: Self.compactWeightsURL, tokenizerURL: Self.tokenizerURL
        )
        let tRed = try emb.embedText("An image with a red background.")
        let tBlue = try emb.embedText("An image with a blue background.")

        var redRGB = [UInt8](repeating: 0, count: 256 * 256 * 3)
        var blueRGB = [UInt8](repeating: 0, count: 256 * 256 * 3)
        for i in 0..<(256 * 256) {
            redRGB[i * 3] = 220; redRGB[i * 3 + 1] = 30; redRGB[i * 3 + 2] = 30
            blueRGB[i * 3] = 30; blueRGB[i * 3 + 1] = 30; blueRGB[i * 3 + 2] = 220
        }
        let iRed = try emb.embedImage(.init(rgb: redRGB, width: 256, height: 256))
        let iBlue = try emb.embedImage(.init(rgb: blueRGB, width: 256, height: 256))

        XCTAssertGreaterThan(
            BidirLMMetalEmbedder.cosineSimilarity(tRed.embedding, iRed.embedding),
            BidirLMMetalEmbedder.cosineSimilarity(tRed.embedding, iBlue.embedding)
        )
        XCTAssertGreaterThan(
            BidirLMMetalEmbedder.cosineSimilarity(tBlue.embedding, iBlue.embedding),
            BidirLMMetalEmbedder.cosineSimilarity(tBlue.embedding, iRed.embedding)
        )
    }
}
