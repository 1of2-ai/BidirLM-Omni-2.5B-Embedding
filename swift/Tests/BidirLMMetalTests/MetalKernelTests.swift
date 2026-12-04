import AVFoundation
import BidirLMHost
import BidirLMMetal
import CoreVideo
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

    // MARK: - Device Profile & Pipeline Verification

    func testDeviceProfileAndPresets() throws {
        let dev = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let detected = try MetalDeviceProfile.detect(device: dev)
        XCTAssertTrue(detected.workingSetGiB > 0)
        XCTAssertGreaterThanOrEqual(detected.maxAudioConvBatchChunks, 1)

        let m1 = MetalDeviceProfile.preset(.m1Base)
        XCTAssertEqual(m1.tier, .legacyStaticReg)
        XCTAssertTrue(m1.useLowRegFallback)
        XCTAssertEqual(m1.defaultInitialMaxSeq, 512)
        XCTAssertEqual(m1.qmvMaxM, 4)
        XCTAssertEqual(m1.batchedQmvMaxM, 8)
        XCTAssertEqual(m1.maxAudioConvBatchChunks, 1)

        let m5 = MetalDeviceProfile.preset(.m5Max)
        XCTAssertEqual(m5.tier, .neuralAccelerator)
        XCTAssertTrue(m5.useNAXKernels)
        XCTAssertTrue(m5.useNativeQuantMPP)
        XCTAssertEqual(m5.qmvMaxM, 8)
        XCTAssertEqual(m5.batchedQmvMaxM, 8)

        let m5Tiled = MetalDeviceProfile.preset(.m5Max, naxMode: .tiled)
        XCTAssertFalse(m5Tiled.useNativeQuantMPP)
        XCTAssertEqual(m5Tiled.batchedQmvMaxM, 8)
    }

    func testAllPipelinesCompileAndMeetOccupancy() throws {
        let dev = try XCTUnwrap(MTLCreateSystemDefaultDevice())

        // Lazy init compiles only the tier-appropriate backbone subset
        let lazyLib = try MetalPipelineLibrary(device: dev, profile: .preset(.m4Max), warmUpBackbone: true, includeUInt4: false)
        XCTAssertGreaterThan(lazyLib.compiledPipelineCount, 0)
        XCTAssertLessThan(lazyLib.compiledPipelineCount, MetalPipelineLibrary.Kernel.allCases.count)

        // Exhaustive verification compiles every kernel in BidirLMShaders.metallib
        let fullLib = try MetalPipelineLibrary(device: dev, warmUpBackbone: false)
        let all = try fullLib.compileAllForVerification()
        XCTAssertEqual(all.count, MetalPipelineLibrary.Kernel.allCases.count)
        for (kernel, pso) in all {
            XCTAssertGreaterThanOrEqual(
                pso.maxTotalThreadsPerThreadgroup, 128,
                "Kernel \(kernel.rawValue) occupancy too low: \(pso.maxTotalThreadsPerThreadgroup)"
            )
            XCTAssertEqual(
                pso.threadExecutionWidth, 32,
                "Kernel \(kernel.rawValue) unexpected SIMD width: \(pso.threadExecutionWidth)"
            )
        }
    }

    // MARK: - Weight Store Corruption & Memory Budget Resilience

    func testMetalWeightStoreRejectsCorruptArchives() throws {
        let dev = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("bidirlm_corrupt_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        // 1. Truncated file (< 32 bytes)
        let truncURL = tmpDir.appendingPathComponent("truncated.bidirmetal")
        try Data(repeating: 0x42, count: 16).write(to: truncURL)
        XCTAssertThrowsError(try MetalWeightStore(url: truncURL, device: dev)) { err in
            guard case MetalWeightStore.StoreError.corruptArchive = err else {
                return XCTFail("Expected corruptArchive, got \(err)")
            }
        }

        // 2. Bad magic
        let badMagicURL = tmpDir.appendingPathComponent("badmagic.bidirmetal")
        var badMagic = Data("NOTMAGIC".utf8)
        badMagic.append(Data(repeating: 0, count: 64))
        try badMagic.write(to: badMagicURL)
        XCTAssertThrowsError(try MetalWeightStore(url: badMagicURL, device: dev)) { err in
            guard case MetalWeightStore.StoreError.invalidMagic = err else {
                return XCTFail("Expected invalidMagic, got \(err)")
            }
        }

        // 3. Oversized header_json_len
        let badHdrURL = tmpDir.appendingPathComponent("badhdr.bidirmetal")
        var badHdr = Data("BIDIRM01".utf8)
        var hugeLen: UInt64 = 1_000_000_000
        var dataOff: UInt64 = 64
        var pad: UInt64 = 0
        withUnsafeBytes(of: &hugeLen) { badHdr.append(contentsOf: $0) }
        withUnsafeBytes(of: &dataOff) { badHdr.append(contentsOf: $0) }
        withUnsafeBytes(of: &pad) { badHdr.append(contentsOf: $0) }
        badHdr.append(Data(repeating: 0, count: 64))
        try badHdr.write(to: badHdrURL)
        XCTAssertThrowsError(try MetalWeightStore(url: badHdrURL, device: dev)) { err in
            guard case MetalWeightStore.StoreError.corruptArchive = err else {
                return XCTFail("Expected corruptArchive, got \(err)")
            }
        }

        func writeSyntheticArchive(name: String, json: String, payloadBytes: Int) throws -> URL {
            let jsonData = Data(json.utf8)
            var hLen = UInt64(jsonData.count)
            var dOff = UInt64(32 + jsonData.count)
            var zero: UInt64 = 0
            var blob = Data("BIDIRM01".utf8)
            withUnsafeBytes(of: &hLen) { blob.append(contentsOf: $0) }
            withUnsafeBytes(of: &dOff) { blob.append(contentsOf: $0) }
            withUnsafeBytes(of: &zero) { blob.append(contentsOf: $0) }
            blob.append(jsonData)
            blob.append(Data(repeating: 0, count: payloadBytes))
            let u = tmpDir.appendingPathComponent(name)
            try blob.write(to: u)
            return u
        }

        // 4. Out-of-bounds tensor range
        let oobJSON = """
        {
          "format": "BIDIRM01", "source_repo": "test", "source_revision": "test",
          "recipe": "test", "tower_quant": "int8_g32", "group_size": 32,
          "text_config": {"hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,"rotary_dim":128,"rms_norm_eps":1e-6,"vocab_size":151936,"rope_theta":1000000,"mrope_section":[24,20,20]},
          "vision_config": {"depth":24,"hidden_size":1024,"intermediate_size":4096,"num_heads":16,"head_dim":64,"out_hidden_size":2048,"patch_size":16,"spatial_merge_size":2,"temporal_patch_size":2,"in_channels":3,"num_position_embeddings":2304,"deepstack_active_indexes":[0,1]},
          "audio_config": {"encoder_layers":18,"d_model":1024,"encoder_ffn_dim":4096,"encoder_attention_heads":16,"head_dim":64,"num_mel_bins":128,"downsample_hidden_size":480,"output_dim":2048,"n_window":50,"n_window_infer":800,"max_source_positions":1500},
          "tensors": {"bad": {"dtype":"fp16","shape":[16],"offset":4096,"bytes":999999}}
        }
        """
        let oobURL = try writeSyntheticArchive(name: "oob.bidirmetal", json: oobJSON, payloadBytes: 64)
        XCTAssertThrowsError(try MetalWeightStore(url: oobURL, device: dev)) { err in
            guard case MetalWeightStore.StoreError.corruptArchive = err else {
                return XCTFail("Expected corruptArchive for OOB tensor, got \(err)")
            }
        }

        // 5. Unsupported architecture (wrong hidden_size)
        let badArchJSON = oobJSON
            .replacingOccurrences(of: "\"hidden_size\":2048", with: "\"hidden_size\":1024")
            .replacingOccurrences(of: "\"bytes\":999999", with: "\"bytes\":32")
            .replacingOccurrences(of: "\"offset\":4096", with: "\"offset\":0")
        let badArchURL = try writeSyntheticArchive(name: "badarch.bidirmetal", json: badArchJSON, payloadBytes: 64)
        XCTAssertThrowsError(try MetalWeightStore(url: badArchURL, device: dev)) { err in
            guard case MetalWeightStore.StoreError.unsupportedArchitecture = err else {
                return XCTFail("Expected unsupportedArchitecture, got \(err)")
            }
        }
    }

    func testMemoryBudgetTextOnlyLongAudioAndTrimMemory() throws {
        let dev = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let arena512 = try MetalScratchArena(device: dev, initialMaxSeq: 512)
        let arena1024 = try MetalScratchArena(device: dev, initialMaxSeq: 1024)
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

        // 30-second synthetic 16 kHz audio must stay strictly under 70 MiB CNN+transformer scratch due to chunk micro-batching
        let nSamples = 30 * 16_000
        var pcm = [Float](repeating: 0, count: nSamples)
        for i in 0..<nSamples {
            pcm[i] = 0.25 * sin(2.0 * Float.pi * 440.0 * Float(i) / 16_000.0)
        }
        let audioRes = try emb.embedAudio(.init(samples16k: pcm))
        XCTAssertEqual(audioRes.embedding.count, 2048)
        XCTAssertLessThan(
            emb.audioEncoder.allocatedScratchBytes, 70 * 1024 * 1024,
            "30 s audio encoder scratch grew unexpectedly: \(emb.audioEncoder.allocatedScratchBytes) bytes"
        )

        // Explicit transient memory release drops tower scratch to 0 B
        try emb.releaseTransientMemory(resetBackboneArena: true)
        XCTAssertEqual(emb.visionEncoder.allocatedScratchBytes, 0)
        XCTAssertEqual(emb.audioEncoder.allocatedScratchBytes, 0)
    }

    // MARK: - Quantized MatMul, SwiGLU & Tower Epilogue Kernel Parity

    private func makeSyntheticQuantFixtures(M: Int, N: Int, K: Int) -> (
        aH: [Float16], aF: [Float],
        wq8: [Int8], sc8: [Float16], wRef8: [Float],
        wq8b: [Int8], sc8b: [Float16], wRef8b: [Float],
        wq4: [UInt8], sm4: [Float16], wRef4: [Float],
        wq4b: [UInt8], sm4b: [Float16], wRef4b: [Float],
        wFP16: [Float16], wRefFP16: [Float]
    ) {
        let nGroups = K / 32
        var aF = [Float](repeating: 0, count: M * K)
        var aH = [Float16](repeating: 0, count: M * K)
        for i in 0..<(M * K) {
            let v = Float(sin(Double(i) * 0.13) * 0.25)
            aH[i] = Float16(v)
            aF[i] = Float(aH[i])
        }

        func genInt8(seed: Int) -> ([Int8], [Float16], [Float]) {
            var wq = [Int8](repeating: 0, count: N * K)
            var sc = [Float16](repeating: 0, count: N * nGroups)
            var ref = [Float](repeating: 0, count: N * K)
            for n in 0..<N {
                for g in 0..<nGroups {
                    let s = Float16(0.008 + 0.0017 * Double((n + g + seed) % 7))
                    sc[n * nGroups + g] = s
                    for i in 0..<32 {
                        let q = Int8(((n * 7 + g * 13 + i * 5 + seed * 19) % 240) - 120)
                        wq[n * K + g * 32 + i] = q
                        ref[n * K + g * 32 + i] = Float(q) * Float(s)
                    }
                }
            }
            return (wq, sc, ref)
        }

        func genUInt4(seed: Int) -> ([UInt8], [Float16], [Float]) {
            var wq = [UInt8](repeating: 0, count: N * (K / 2))
            var sm = [Float16](repeating: 0, count: N * nGroups * 2)
            var ref = [Float](repeating: 0, count: N * K)
            for n in 0..<N {
                for g in 0..<nGroups {
                    let s = Float16(0.04 + 0.009 * Double((n + g + seed) % 5))
                    let mn = Float16(-0.30 + 0.04 * Double((n * 3 + g + seed) % 4))
                    sm[(n * nGroups + g) * 2] = s
                    sm[(n * nGroups + g) * 2 + 1] = mn
                    for i in 0..<16 {
                        let q0 = UInt8((n + g + i * 3 + seed) & 15)
                        let q1 = UInt8((n * 5 + g + i * 7 + seed * 3) & 15)
                        wq[n * (K / 2) + g * 16 + i] = q0 | (q1 << 4)
                        ref[n * K + g * 32 + i * 2] = Float(q0) * Float(s) + Float(mn)
                        ref[n * K + g * 32 + i * 2 + 1] = Float(q1) * Float(s) + Float(mn)
                    }
                }
            }
            return (wq, sm, ref)
        }

        let (wq8, sc8, wRef8) = genInt8(seed: 1)
        let (wq8b, sc8b, wRef8b) = genInt8(seed: 11)
        let (wq4, sm4, wRef4) = genUInt4(seed: 2)
        let (wq4b, sm4b, wRef4b) = genUInt4(seed: 13)
        var wFP16 = [Float16](repeating: 0, count: N * K)
        var wRefFP16 = [Float](repeating: 0, count: N * K)
        for i in 0..<(N * K) {
            wFP16[i] = Float16(wRef8[i])
            wRefFP16[i] = Float(wFP16[i])
        }
        return (aH, aF, wq8, sc8, wRef8, wq8b, sc8b, wRef8b, wq4, sm4, wRef4, wq4b, sm4b, wRef4b, wFP16, wRefFP16)
    }

    private func cpuMatMul(_ A: [Float], _ W: [Float], M: Int, N: Int, K: Int) -> [Float] {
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

    func testQuantMatMulAllBackboneVariantsVsCPU() throws {
        let dev = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let queue = try XCTUnwrap(dev.makeCommandQueue())
        let lib = try MetalPipelineLibrary(device: dev, warmUpBackbone: false)

        // Non-multiple-of-64 N=100, odd nGroups=3 (K=96) to verify tail and group-boundary guards!
        let N = 100
        let K = 96
        let testMs = [1, 4, 12, 37, 70, 260]

        for M in testMs {
            let fx = makeSyntheticQuantFixtures(M: M, N: N, K: K)
            let ref8 = cpuMatMul(fx.aF, fx.wRef8, M: M, N: N, K: K)
            let ref4 = cpuMatMul(fx.aF, fx.wRef4, M: M, N: N, K: K)
            var residH = [Float16](repeating: 0, count: M * N)
            var residF = [Float](repeating: 0, count: M * N)
            for i in 0..<(M * N) {
                residH[i] = Float16(cos(Double(i) * 0.05) * 0.3)
                residF[i] = Float(residH[i])
            }

            let aBuf = try XCTUnwrap(dev.makeBuffer(bytes: fx.aH, length: fx.aH.count * 2, options: .storageModeShared))
            let w8Buf = try XCTUnwrap(dev.makeBuffer(bytes: fx.wq8, length: fx.wq8.count, options: .storageModeShared))
            let s8Buf = try XCTUnwrap(dev.makeBuffer(bytes: fx.sc8, length: fx.sc8.count * 2, options: .storageModeShared))
            let w4Buf = try XCTUnwrap(dev.makeBuffer(bytes: fx.wq4, length: fx.wq4.count, options: .storageModeShared))
            let s4Buf = try XCTUnwrap(dev.makeBuffer(bytes: fx.sm4, length: fx.sm4.count * 2, options: .storageModeShared))
            let rBuf = try XCTUnwrap(dev.makeBuffer(bytes: residH, length: residH.count * 2, options: .storageModeShared))
            let outBuf = try XCTUnwrap(dev.makeBuffer(length: max(M * N * 2, 256), options: .storageModeShared))

            enum Mode { case tiled(Int), qmv, qmvBatch }
            func run(_ k: MetalPipelineLibrary.Kernel, _ wBuf: MTLBuffer, _ sBuf: MTLBuffer, _ mode: Mode, _ addRes: UInt32, _ ref: [Float]) throws {
                let pipe = try lib.pso(k)
                var qp = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: addRes)
                let cmd = try XCTUnwrap(queue.makeCommandBuffer())
                let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
                enc.setComputePipelineState(pipe)
                enc.setBuffer(aBuf, offset: 0, index: 0)
                enc.setBuffer(wBuf, offset: 0, index: 1)
                enc.setBuffer(sBuf, offset: 0, index: 2)
                enc.setBuffer(rBuf, offset: 0, index: 3)
                enc.setBuffer(outBuf, offset: 0, index: 4)
                enc.setBytes(&qp, length: MemoryLayout<QmmParams>.size, index: 5)
                switch mode {
                case .qmv:
                    enc.dispatchThreadgroups(MTLSize(width: (N + 7) / 8, height: M, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                case .qmvBatch:
                    enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: (M + 15) / 16, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                case .tiled(let bm):
                    enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + bm - 1) / bm, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                enc.endEncoding()
                _ = try MetalPipelineLibrary.commitAndWait(cmd, stage: k.rawValue)

                let ptr = outBuf.contents().bindMemory(to: Float16.self, capacity: M * N)
                var maxErr: Float = 0
                for i in 0..<(M * N) {
                    let expVal = ref[i] + (addRes != 0 ? residF[i] : 0)
                    maxErr = max(maxErr, abs(Float(ptr[i]) - expVal))
                }
                XCTAssertLessThan(maxErr, 2e-2, "\(k.rawValue) M=\(M) addRes=\(addRes) maxErr=\(maxErr)")
            }

            let addResCases: [UInt32] = (M == 12) ? [0, 1] : [0]
            for addRes in addResCases {
                try run(.qmmInt8G32M16, w8Buf, s8Buf, .tiled(16), addRes, ref8)
                try run(.qmmInt8G32M32, w8Buf, s8Buf, .tiled(32), addRes, ref8)
                try run(.qmmInt8G32, w8Buf, s8Buf, .tiled(64), addRes, ref8)
                try run(.qmmInt8G32M128, w8Buf, s8Buf, .tiled(128), addRes, ref8)
                try run(.qmmInt8G32NAXM16, w8Buf, s8Buf, .tiled(16), addRes, ref8)
                try run(.qmmInt8G32NAXM32, w8Buf, s8Buf, .tiled(32), addRes, ref8)
                try run(.qmmInt8G32NAX, w8Buf, s8Buf, .tiled(64), addRes, ref8)
                try run(.qmmInt8G32NAXM128, w8Buf, s8Buf, .tiled(128), addRes, ref8)
                try run(.qmvInt8G32, w8Buf, s8Buf, .qmv, addRes, ref8)
                try run(.qmvBatchInt8G32, w8Buf, s8Buf, .qmvBatch, addRes, ref8)

                try run(.qmmUInt4G32M16, w4Buf, s4Buf, .tiled(16), addRes, ref4)
                try run(.qmmUInt4G32M32, w4Buf, s4Buf, .tiled(32), addRes, ref4)
                try run(.qmmUInt4G32, w4Buf, s4Buf, .tiled(64), addRes, ref4)
                try run(.qmmUInt4G32M128, w4Buf, s4Buf, .tiled(128), addRes, ref4)
                try run(.qmmUInt4G32NAXM16, w4Buf, s4Buf, .tiled(16), addRes, ref4)
                try run(.qmmUInt4G32NAXM32, w4Buf, s4Buf, .tiled(32), addRes, ref4)
                try run(.qmmUInt4G32NAX, w4Buf, s4Buf, .tiled(64), addRes, ref4)
                try run(.qmmUInt4G32NAXM128, w4Buf, s4Buf, .tiled(128), addRes, ref4)
                try run(.qmvUInt4G32, w4Buf, s4Buf, .qmv, addRes, ref4)
                try run(.qmvBatchUInt4G32, w4Buf, s4Buf, .qmvBatch, addRes, ref4)
            }
        }
    }

    func testQuantSwiGLUAllVariantsVsCPU() throws {
        let dev = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let queue = try XCTUnwrap(dev.makeCommandQueue())
        let lib = try MetalPipelineLibrary(device: dev, warmUpBackbone: false)

        let N = 100
        let K = 96
        for M in [1, 7, 19, 70, 140] {
            let fx = makeSyntheticQuantFixtures(M: M, N: N, K: K)
            let g8 = cpuMatMul(fx.aF, fx.wRef8, M: M, N: N, K: K)
            let u8 = cpuMatMul(fx.aF, fx.wRef8b, M: M, N: N, K: K)
            let g4 = cpuMatMul(fx.aF, fx.wRef4, M: M, N: N, K: K)
            let u4 = cpuMatMul(fx.aF, fx.wRef4b, M: M, N: N, K: K)
            let ref8 = zip(g8, u8).map { g, u in (g / (1.0 + exp(-g))) * u }
            let ref4 = zip(g4, u4).map { g, u in (g / (1.0 + exp(-g))) * u }

            let aBuf = try XCTUnwrap(dev.makeBuffer(bytes: fx.aH, length: fx.aH.count * 2, options: .storageModeShared))
            let wg8 = try XCTUnwrap(dev.makeBuffer(bytes: fx.wq8, length: fx.wq8.count, options: .storageModeShared))
            let sg8 = try XCTUnwrap(dev.makeBuffer(bytes: fx.sc8, length: fx.sc8.count * 2, options: .storageModeShared))
            let wu8 = try XCTUnwrap(dev.makeBuffer(bytes: fx.wq8b, length: fx.wq8b.count, options: .storageModeShared))
            let su8 = try XCTUnwrap(dev.makeBuffer(bytes: fx.sc8b, length: fx.sc8b.count * 2, options: .storageModeShared))
            let wg4 = try XCTUnwrap(dev.makeBuffer(bytes: fx.wq4, length: fx.wq4.count, options: .storageModeShared))
            let sg4 = try XCTUnwrap(dev.makeBuffer(bytes: fx.sm4, length: fx.sm4.count * 2, options: .storageModeShared))
            let wu4 = try XCTUnwrap(dev.makeBuffer(bytes: fx.wq4b, length: fx.wq4b.count, options: .storageModeShared))
            let su4 = try XCTUnwrap(dev.makeBuffer(bytes: fx.sm4b, length: fx.sm4b.count * 2, options: .storageModeShared))
            let outBuf = try XCTUnwrap(dev.makeBuffer(length: max(M * N * 2, 256), options: .storageModeShared))

            enum Mode { case tiled(Int), qmv, qmvBatch }
            func run(_ k: MetalPipelineLibrary.Kernel, _ wg: MTLBuffer, _ sg: MTLBuffer, _ wu: MTLBuffer, _ su: MTLBuffer, _ mode: Mode, _ ref: [Float]) throws {
                let pipe = try lib.pso(k)
                var qp = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: 0)
                let cmd = try XCTUnwrap(queue.makeCommandBuffer())
                let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
                enc.setComputePipelineState(pipe)
                enc.setBuffer(aBuf, offset: 0, index: 0)
                enc.setBuffer(wg, offset: 0, index: 1)
                enc.setBuffer(sg, offset: 0, index: 2)
                enc.setBuffer(wu, offset: 0, index: 3)
                enc.setBuffer(su, offset: 0, index: 4)
                enc.setBuffer(outBuf, offset: 0, index: 5)
                enc.setBytes(&qp, length: MemoryLayout<QmmParams>.size, index: 6)
                switch mode {
                case .qmv:
                    enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: M, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                case .qmvBatch:
                    enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: (M + 7) / 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                case .tiled(let bm):
                    enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + bm - 1) / bm, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                enc.endEncoding()
                _ = try MetalPipelineLibrary.commitAndWait(cmd, stage: k.rawValue)

                let ptr = outBuf.contents().bindMemory(to: Float16.self, capacity: M * N)
                var maxErr: Float = 0
                for i in 0..<(M * N) { maxErr = max(maxErr, abs(Float(ptr[i]) - ref[i])) }
                XCTAssertLessThan(maxErr, 2.5e-2, "\(k.rawValue) M=\(M) maxErr=\(maxErr)")
            }

            try run(.qmmSwiGLUInt8G32M16, wg8, sg8, wu8, su8, .tiled(16), ref8)
            try run(.qmmSwiGLUInt8G32M32, wg8, sg8, wu8, su8, .tiled(32), ref8)
            try run(.qmmSwiGLUInt8G32, wg8, sg8, wu8, su8, .tiled(64), ref8)
            try run(.qmmSwiGLUInt8G32M128, wg8, sg8, wu8, su8, .tiled(128), ref8)
            try run(.qmmSwiGLUInt8G32NAXM16, wg8, sg8, wu8, su8, .tiled(16), ref8)
            try run(.qmmSwiGLUInt8G32NAXM32, wg8, sg8, wu8, su8, .tiled(32), ref8)
            try run(.qmmSwiGLUInt8G32NAX, wg8, sg8, wu8, su8, .tiled(64), ref8)
            try run(.qmmSwiGLUInt8G32NAXM128, wg8, sg8, wu8, su8, .tiled(128), ref8)
            try run(.qmvSwiGLUInt8G32, wg8, sg8, wu8, su8, .qmv, ref8)
            try run(.qmvBatchSwiGLUInt8G32, wg8, sg8, wu8, su8, .qmvBatch, ref8)

            try run(.qmmSwiGLUUInt4G32M16, wg4, sg4, wu4, su4, .tiled(16), ref4)
            try run(.qmmSwiGLUUInt4G32M32, wg4, sg4, wu4, su4, .tiled(32), ref4)
            try run(.qmmSwiGLUUInt4G32, wg4, sg4, wu4, su4, .tiled(64), ref4)
            try run(.qmmSwiGLUUInt4G32M128, wg4, sg4, wu4, su4, .tiled(128), ref4)
            try run(.qmmSwiGLUUInt4G32NAXM16, wg4, sg4, wu4, su4, .tiled(16), ref4)
            try run(.qmmSwiGLUUInt4G32NAXM32, wg4, sg4, wu4, su4, .tiled(32), ref4)
            try run(.qmmSwiGLUUInt4G32NAX, wg4, sg4, wu4, su4, .tiled(64), ref4)
            try run(.qmmSwiGLUUInt4G32NAXM128, wg4, sg4, wu4, su4, .tiled(128), ref4)
            try run(.qmvSwiGLUUInt4G32, wg4, sg4, wu4, su4, .qmv, ref4)
            try run(.qmvBatchSwiGLUUInt4G32, wg4, sg4, wu4, su4, .qmvBatch, ref4)
        }
    }

    func testTowerMatMulAllVariantsAndEpiloguesVsCPU() throws {
        let dev = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let queue = try XCTUnwrap(dev.makeCommandQueue())
        let lib = try MetalPipelineLibrary(device: dev, warmUpBackbone: false)

        let M = 70, N = 100, K = 96 // 3 groups (odd) + non-multiple-of-64 N
        let fx = makeSyntheticQuantFixtures(M: M, N: N, K: K)
        let baseFP16 = cpuMatMul(fx.aF, fx.wRefFP16, M: M, N: N, K: K)
        let baseQ8 = cpuMatMul(fx.aF, fx.wRef8, M: M, N: N, K: K)

        var bias = [Float](repeating: 0, count: N)
        for n in 0..<N { bias[n] = Float(sin(Double(n) * 0.21) * 0.25) }
        var resid = [Float](repeating: 0, count: M * N)
        for i in 0..<(M * N) { resid[i] = Float(cos(Double(i) * 0.07) * 0.4) }

        let aBuf = try XCTUnwrap(dev.makeBuffer(bytes: fx.aH, length: fx.aH.count * 2, options: .storageModeShared))
        let wFP16Buf = try XCTUnwrap(dev.makeBuffer(bytes: fx.wFP16, length: fx.wFP16.count * 2, options: .storageModeShared))
        let w8Buf = try XCTUnwrap(dev.makeBuffer(bytes: fx.wq8, length: fx.wq8.count, options: .storageModeShared))
        let s8Buf = try XCTUnwrap(dev.makeBuffer(bytes: fx.sc8, length: fx.sc8.count * 2, options: .storageModeShared))
        let bBuf = try XCTUnwrap(dev.makeBuffer(bytes: bias, length: bias.count * 4, options: .storageModeShared))
        let rBuf = try XCTUnwrap(dev.makeBuffer(bytes: resid, length: resid.count * 4, options: .storageModeShared))
        let out32 = try XCTUnwrap(dev.makeBuffer(length: M * N * 4, options: .storageModeShared))
        let out16 = try XCTUnwrap(dev.makeBuffer(length: M * N * 2, options: .storageModeShared))

        func applyEpilogue(_ base: [Float], mode: UInt32) -> [Float] {
            var out = [Float](repeating: 0, count: M * N)
            for m in 0..<M {
                for n in 0..<N {
                    var v = base[m * N + n]
                    if mode <= 4 { v += bias[n] }
                    switch mode {
                    case 1:
                        let x = Double(v)
                        out[m * N + n] = Float(0.5 * x * (1.0 + tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))))
                    case 2:
                        out[m * N + n] = resid[m * N + n] + v
                    case 3:
                        let x = Double(v)
                        out[m * N + n] = Float(0.5 * x * (1.0 + erf(x * 0.7071067811865476)))
                    default:
                        out[m * N + n] = v
                    }
                }
            }
            return out
        }

        // Dense FP16 tower variants across all 7 epilogue modes
        for (k, bm) in [(MetalPipelineLibrary.Kernel.gemmFP16MPP, 64), (.gemmFP16MPPM128, 128)] {
            let pipe = try lib.pso(k)
            for mode in UInt32(0)...UInt32(6) {
                var gp = GemmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), epilogueMode: mode)
                let cmd = try XCTUnwrap(queue.makeCommandBuffer())
                let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
                enc.setComputePipelineState(pipe)
                enc.setBuffer(aBuf, offset: 0, index: 0)
                enc.setBuffer(wFP16Buf, offset: 0, index: 1)
                enc.setBuffer(bBuf, offset: 0, index: 2)
                enc.setBuffer(rBuf, offset: 0, index: 3)
                enc.setBuffer(out32, offset: 0, index: 4)
                enc.setBuffer(out16, offset: 0, index: 5)
                enc.setBytes(&gp, length: MemoryLayout<GemmParams>.size, index: 6)
                enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + bm - 1) / bm, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                enc.endEncoding()
                _ = try MetalPipelineLibrary.commitAndWait(cmd, stage: k.rawValue)

                let ref = applyEpilogue(baseFP16, mode: mode)
                let isFP16Out = (mode == 1 || mode == 3 || mode == 4 || mode == 6)
                var maxErr: Float = 0
                if isFP16Out {
                    let ptr = out16.contents().bindMemory(to: Float16.self, capacity: M * N)
                    for i in 0..<(M * N) { maxErr = max(maxErr, abs(Float(ptr[i]) - ref[i])) }
                } else {
                    let ptr = out32.contents().bindMemory(to: Float.self, capacity: M * N)
                    for i in 0..<(M * N) { maxErr = max(maxErr, abs(ptr[i] - ref[i])) }
                }
                XCTAssertLessThan(maxErr, 2e-2, "\(k.rawValue) mode=\(mode) maxErr=\(maxErr)")
            }
        }

        // Quantized int8_g32 tower variants (tiled + NAX, BM in {16, 32, 64, 128}) across all 7 epilogues
        let quantTowers: [(MetalPipelineLibrary.Kernel, Int)] = [
            (.qmmTowerInt8G32M16, 16), (.qmmTowerInt8G32M32, 32), (.qmmTowerInt8G32, 64), (.qmmTowerInt8G32M128, 128),
            (.qmmTowerInt8G32NAXM16, 16), (.qmmTowerInt8G32NAXM32, 32), (.qmmTowerInt8G32NAX, 64), (.qmmTowerInt8G32NAXM128, 128),
        ]
        for (k, bm) in quantTowers {
            let pipe = try lib.pso(k)
            for mode in UInt32(0)...UInt32(6) {
                var gp = GemmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), epilogueMode: mode)
                let cmd = try XCTUnwrap(queue.makeCommandBuffer())
                let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
                enc.setComputePipelineState(pipe)
                enc.setBuffer(aBuf, offset: 0, index: 0)
                enc.setBuffer(w8Buf, offset: 0, index: 1)
                enc.setBuffer(s8Buf, offset: 0, index: 2)
                enc.setBuffer(bBuf, offset: 0, index: 3)
                enc.setBuffer(rBuf, offset: 0, index: 4)
                enc.setBuffer(out32, offset: 0, index: 5)
                enc.setBuffer(out16, offset: 0, index: 6)
                enc.setBytes(&gp, length: MemoryLayout<GemmParams>.size, index: 7)
                enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + bm - 1) / bm, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                enc.endEncoding()
                _ = try MetalPipelineLibrary.commitAndWait(cmd, stage: k.rawValue)

                let ref = applyEpilogue(baseQ8, mode: mode)
                let isFP16Out = (mode == 1 || mode == 3 || mode == 4 || mode == 6)
                var maxErr: Float = 0
                if isFP16Out {
                    let ptr = out16.contents().bindMemory(to: Float16.self, capacity: M * N)
                    for i in 0..<(M * N) { maxErr = max(maxErr, abs(Float(ptr[i]) - ref[i])) }
                } else {
                    let ptr = out32.contents().bindMemory(to: Float.self, capacity: M * N)
                    for i in 0..<(M * N) { maxErr = max(maxErr, abs(ptr[i] - ref[i])) }
                }
                XCTAssertLessThan(maxErr, 2e-2, "\(k.rawValue) mode=\(mode) maxErr=\(maxErr)")
            }
        }
    }

    // MARK: - AudioConv.metal Kernel Parity (Including Chunk Micro-Batching)

    func testAudioConvKernelsAndMicroBatchedPackValidVsCPU() throws {
        let dev = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let queue = try XCTUnwrap(dev.makeCommandQueue())
        let lib = try MetalPipelineLibrary(device: dev, warmUpBackbone: false)

        // 1. audio_conv2d_s2_c1
        let B = 2, inH = 128, inW = 12, outH = 64, outW = 6
        var mel = [Float16](repeating: 0, count: B * inH * inW)
        for i in 0..<mel.count { mel[i] = Float16(sin(Double(i) * 0.09) * 0.5) }
        var w1 = [Float16](repeating: 0, count: 480 * 9)
        for i in 0..<w1.count { w1[i] = Float16(cos(Double(i) * 0.17) * 0.2) }
        var b1 = [Float](repeating: 0, count: 480)
        for i in 0..<480 { b1[i] = Float(sin(Double(i) * 0.05) * 0.1) }

        let melBuf = try XCTUnwrap(dev.makeBuffer(bytes: mel, length: mel.count * 2, options: .storageModeShared))
        let w1Buf = try XCTUnwrap(dev.makeBuffer(bytes: w1, length: w1.count * 2, options: .storageModeShared))
        let b1Buf = try XCTUnwrap(dev.makeBuffer(bytes: b1, length: b1.count * 4, options: .storageModeShared))
        let c1Out = try XCTUnwrap(dev.makeBuffer(length: B * outH * outW * 480 * 2, options: .storageModeShared))

        var p1 = AudioConv1Params(numChunks: UInt32(B), inH: UInt32(inH), inW: UInt32(inW), outH: UInt32(outH), outW: UInt32(outW))
        let cmd1 = try XCTUnwrap(queue.makeCommandBuffer())
        let enc1 = try XCTUnwrap(cmd1.makeComputeCommandEncoder())
        enc1.setComputePipelineState(try lib.pso(.audioConv2DS2C1))
        enc1.setBuffer(melBuf, offset: 0, index: 0)
        enc1.setBuffer(w1Buf, offset: 0, index: 1)
        enc1.setBuffer(b1Buf, offset: 0, index: 2)
        enc1.setBuffer(c1Out, offset: 0, index: 3)
        enc1.setBytes(&p1, length: MemoryLayout<AudioConv1Params>.size, index: 4)
        enc1.dispatchThreadgroups(MTLSize(width: outW, height: outH, depth: B), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc1.endEncoding()
        _ = try MetalPipelineLibrary.commitAndWait(cmd1, stage: "audio_conv2d_s2_c1")

        let c1Ptr = c1Out.contents().bindMemory(to: Float16.self, capacity: B * outH * outW * 480)
        var maxConv1Err: Float = 0
        for b in 0..<B {
            for oy in [0, 31, 63] {
                for ox in [0, 3, 5] {
                    for c in [0, 127, 479] {
                        var acc = b1[c]
                        for kh in 0..<3 {
                            let iy = oy * 2 + kh - 1
                            for kw in 0..<3 {
                                let ix = ox * 2 + kw - 1
                                if iy >= 0 && iy < inH && ix >= 0 && ix < inW {
                                    let xv = Float(mel[(b * inH + iy) * inW + ix])
                                    acc += xv * Float(w1[c * 9 + kh * 3 + kw])
                                }
                            }
                        }
                        let ref = Float(0.5 * Double(acc) * (1.0 + erf(Double(acc) * 0.7071067811865476)))
                        let got = Float(c1Ptr[((b * outH + oy) * outW + ox) * 480 + c])
                        maxConv1Err = max(maxConv1Err, abs(got - ref))
                    }
                }
            }
        }
        XCTAssertLessThan(maxConv1Err, 5e-3, "audio_conv2d_s2_c1 maxErr=\(maxConv1Err)")

        // 2. audio_im2col_s2_nhwc on c1Out [B, 64, 6, 480] -> [B * 32 * 3, 4320]
        let imOutH = 32, imOutW = 3
        let imOut = try XCTUnwrap(dev.makeBuffer(length: B * imOutH * imOutW * 4320 * 2, options: .storageModeShared))
        var pIm = AudioIm2ColParams(numChunks: UInt32(B), inH: UInt32(outH), inW: UInt32(outW), outH: UInt32(imOutH), outW: UInt32(imOutW))
        let cmdIm = try XCTUnwrap(queue.makeCommandBuffer())
        let encIm = try XCTUnwrap(cmdIm.makeComputeCommandEncoder())
        encIm.setComputePipelineState(try lib.pso(.audioIm2ColS2NHWC))
        encIm.setBuffer(c1Out, offset: 0, index: 0)
        encIm.setBuffer(imOut, offset: 0, index: 1)
        encIm.setBytes(&pIm, length: MemoryLayout<AudioIm2ColParams>.size, index: 2)
        encIm.dispatchThreadgroups(MTLSize(width: 1, height: imOutH * imOutW, depth: B), threadsPerThreadgroup: MTLSize(width: 120, height: 1, depth: 1))
        encIm.endEncoding()
        _ = try MetalPipelineLibrary.commitAndWait(cmdIm, stage: "audio_im2col_s2_nhwc")

        let imPtr = imOut.contents().bindMemory(to: Float16.self, capacity: B * imOutH * imOutW * 4320)
        for b in 0..<B {
            for oy in [0, 15, 31] {
                for ox in [0, 1, 2] {
                    let row = b * (imOutH * imOutW) + oy * imOutW + ox
                    for kh in 0..<3 {
                        let iy = oy * 2 + kh - 1
                        for kw in 0..<3 {
                            let ix = ox * 2 + kw - 1
                            let kIdx = kh * 3 + kw
                            for c in [0, 7, 479] {
                                let got = imPtr[row * 4320 + kIdx * 480 + c]
                                let exp: Float16 = (iy >= 0 && iy < outH && ix >= 0 && ix < outW)
                                    ? c1Ptr[((b * outH + iy) * outW + ix) * 480 + c]
                                    : 0
                                XCTAssertEqual(got, exp, "im2col mismatch at b=\(b),oy=\(oy),ox=\(ox),k=\(kIdx),c=\(c)")
                            }
                        }
                    }
                }
            }
        }

        // 3. audio_conv3_pack_valid with TWO micro-batches (chunkBase=0 & chunkBase=2)
        let c3OutH = 16, c3OutW = 4
        // 3 global chunks: chunk 0 has 3 valid tokens, chunk 1 has 2, chunk 2 has 4 -> total 9 tokens
        let tokenChunk: [Int32] = [0, 0, 0, 1, 1, 2, 2, 2, 2]
        let tokenPos: [Int32]   = [0, 1, 2, 0, 1, 0, 1, 2, 3]
        var batchA = [Float16](repeating: 0, count: 2 * c3OutH * c3OutW * 480) // chunks 0..1
        var batchB = [Float16](repeating: 0, count: 1 * c3OutH * c3OutW * 480) // chunk 2
        for i in 0..<batchA.count { batchA[i] = Float16(Double(i % 997) * 0.001) }
        for i in 0..<batchB.count { batchB[i] = Float16(Double((i + 17) % 997) * -0.001) }

        let bABuf = try XCTUnwrap(dev.makeBuffer(bytes: batchA, length: batchA.count * 2, options: .storageModeShared))
        let bBBuf = try XCTUnwrap(dev.makeBuffer(bytes: batchB, length: batchB.count * 2, options: .storageModeShared))
        let tcBuf = try XCTUnwrap(dev.makeBuffer(bytes: tokenChunk, length: tokenChunk.count * 4, options: .storageModeShared))
        let tpBuf = try XCTUnwrap(dev.makeBuffer(bytes: tokenPos, length: tokenPos.count * 4, options: .storageModeShared))
        let packedBuf = try XCTUnwrap(dev.makeBuffer(length: 9 * 7680 * 2, options: .storageModeShared))

        let cmdPk = try XCTUnwrap(queue.makeCommandBuffer())
        let encPk = try XCTUnwrap(cmdPk.makeComputeCommandEncoder())
        encPk.setComputePipelineState(try lib.pso(.audioConv3PackValid))
        // Micro-batch 0: chunks 0..1, tokens 0..4 (count 5)
        var pk0 = AudioPackValidParams(batchTokens: 5, outH: UInt32(c3OutH), outW: UInt32(c3OutW), chunkBase: 0, tokenOffset: 0)
        encPk.setBuffer(bABuf, offset: 0, index: 0)
        encPk.setBuffer(tcBuf, offset: 0, index: 1)
        encPk.setBuffer(tpBuf, offset: 0, index: 2)
        encPk.setBuffer(packedBuf, offset: 0, index: 3)
        encPk.setBytes(&pk0, length: MemoryLayout<AudioPackValidParams>.size, index: 4)
        encPk.dispatchThreadgroups(MTLSize(width: c3OutH, height: 5, depth: 1), threadsPerThreadgroup: MTLSize(width: 120, height: 1, depth: 1))
        // Micro-batch 1: chunk 2, tokens 5..8 (count 4)
        var pk1 = AudioPackValidParams(batchTokens: 4, outH: UInt32(c3OutH), outW: UInt32(c3OutW), chunkBase: 2, tokenOffset: 5)
        encPk.setBuffer(bBBuf, offset: 0, index: 0)
        encPk.setBytes(&pk1, length: MemoryLayout<AudioPackValidParams>.size, index: 4)
        encPk.dispatchThreadgroups(MTLSize(width: c3OutH, height: 4, depth: 1), threadsPerThreadgroup: MTLSize(width: 120, height: 1, depth: 1))
        encPk.endEncoding()
        _ = try MetalPipelineLibrary.commitAndWait(cmdPk, stage: "audio_conv3_pack_valid")

        let pkPtr = packedBuf.contents().bindMemory(to: Float16.self, capacity: 9 * 7680)
        for tok in 0..<9 {
            let gChunk = Int(tokenChunk[tok])
            let t = Int(tokenPos[tok])
            for f in [0, 7, 15] {
                for c in [0, 239, 479] {
                    let got = pkPtr[(tok * c3OutH + f) * 480 + c]
                    let exp: Float16 = (gChunk < 2)
                        ? batchA[((gChunk * c3OutH + f) * c3OutW + t) * 480 + c]
                        : batchB[(((gChunk - 2) * c3OutH + f) * c3OutW + t) * 480 + c]
                    XCTAssertEqual(got, exp, "pack_valid mismatch tok=\(tok),f=\(f),c=\(c)")
                }
            }
        }

        // 4. audio_add_sinusoid_pos
        let nTok = 9, dim = 1024
        let xPos = [Float](repeating: 0.25, count: nTok * dim)
        let xBuf = try XCTUnwrap(dev.makeBuffer(bytes: xPos, length: xPos.count * 4, options: .storageModeShared))
        var pp = AudioPosParams(totalTokens: UInt32(nTok), dim: UInt32(dim))
        let cmdPos = try XCTUnwrap(queue.makeCommandBuffer())
        let encPos = try XCTUnwrap(cmdPos.makeComputeCommandEncoder())
        encPos.setComputePipelineState(try lib.pso(.audioAddSinusoidPos))
        encPos.setBuffer(xBuf, offset: 0, index: 0)
        encPos.setBuffer(tpBuf, offset: 0, index: 1)
        encPos.setBytes(&pp, length: MemoryLayout<AudioPosParams>.size, index: 2)
        encPos.dispatchThreadgroups(MTLSize(width: 4, height: nTok, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        encPos.endEncoding()
        _ = try MetalPipelineLibrary.commitAndWait(cmdPos, stage: "audio_add_sinusoid_pos")

        let xOut = xBuf.contents().bindMemory(to: Float.self, capacity: nTok * dim)
        let logInc = log(10000.0) / 511.0
        var maxPosErr: Float = 0
        for tok in 0..<nTok {
            let pos = Double(tokenPos[tok])
            for i in [0, 17, 255, 511] {
                let angle = pos * exp(-logInc * Double(i))
                maxPosErr = max(maxPosErr, abs(xOut[tok * dim + i] - Float(0.25 + sin(angle))))
                maxPosErr = max(maxPosErr, abs(xOut[tok * dim + 512 + i] - Float(0.25 + cos(angle))))
            }
        }
        XCTAssertLessThan(maxPosErr, 1e-5, "audio_add_sinusoid_pos maxErr=\(maxPosErr)")
        _ = xPos.count
    }

    // MARK: - NormAndPreprocess.metal Kernel Parity

    func testNormAndPreprocessKernelsVsCPU() throws {
        let dev = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let queue = try XCTUnwrap(dev.makeCommandQueue())
        let lib = try MetalPipelineLibrary(device: dev, warmUpBackbone: false)

        // 1. GPU vs CPU Pillow bicubic + merge-block patch pack: BIT-EXACT parity!
        let srcW = 173, srcH = 119
        var rgb = [UInt8](repeating: 0, count: srcW * srcH * 3)
        for y in 0..<srcH {
            for x in 0..<srcW {
                let idx = (y * srcW + x) * 3
                rgb[idx] = UInt8((x * 7 + y * 3) & 255)
                rgb[idx + 1] = UInt8((x * 11 + y * 13) & 255)
                rgb[idx + 2] = UInt8((x * 5 + y * 17) & 255)
            }
        }
        let geom = VisionGeometry.smartResize(width: srcW, height: srcH)
        let cpuPatchesF32 = ImagePreprocess.preprocessToPatches(rgb: rgb, inWidth: srcW, inHeight: srcH, geometry: geom)
        let hc = ImagePreprocess.precomputeCoeffs(inSize: srcW, outSize: geom.width)
        let vc = ImagePreprocess.precomputeCoeffs(inSize: srcH, outSize: geom.height)

        let rgbBuf = try XCTUnwrap(dev.makeBuffer(bytes: rgb, length: rgb.count, options: .storageModeShared))
        let hXm = try XCTUnwrap(dev.makeBuffer(bytes: hc.xmins.map { Int32($0) }, length: geom.width * 4, options: .storageModeShared))
        let hCn = try XCTUnwrap(dev.makeBuffer(bytes: hc.counts.map { Int32($0) }, length: geom.width * 4, options: .storageModeShared))
        let hCf = try XCTUnwrap(dev.makeBuffer(bytes: hc.coeffs, length: hc.coeffs.count * 4, options: .storageModeShared))
        let vXm = try XCTUnwrap(dev.makeBuffer(bytes: vc.xmins.map { Int32($0) }, length: geom.height * 4, options: .storageModeShared))
        let vCn = try XCTUnwrap(dev.makeBuffer(bytes: vc.counts.map { Int32($0) }, length: geom.height * 4, options: .storageModeShared))
        let vCf = try XCTUnwrap(dev.makeBuffer(bytes: vc.coeffs, length: vc.coeffs.count * 4, options: .storageModeShared))
        let horizBuf = try XCTUnwrap(dev.makeBuffer(length: srcH * geom.width * 3, options: .storageModeShared))
        let patchBuf = try XCTUnwrap(dev.makeBuffer(length: geom.numPatches * 1536 * 2, options: .storageModeShared))

        var hp = BicubicPassParams(inSize: UInt32(srcW), outSize: UInt32(geom.width), otherDim: UInt32(srcH), ksize: UInt32(hc.ksize), patchW: UInt32(geom.patchW), patchH: UInt32(geom.patchH))
        var vp = BicubicPassParams(inSize: UInt32(srcH), outSize: UInt32(geom.height), otherDim: UInt32(geom.width), ksize: UInt32(vc.ksize), patchW: UInt32(geom.patchW), patchH: UInt32(geom.patchH))

        let cmdBic = try XCTUnwrap(queue.makeCommandBuffer())
        let encBic = try XCTUnwrap(cmdBic.makeComputeCommandEncoder())
        encBic.setComputePipelineState(try lib.pso(.bicubicHorizPillow))
        encBic.setBuffer(rgbBuf, offset: 0, index: 0)
        encBic.setBuffer(hXm, offset: 0, index: 1)
        encBic.setBuffer(hCn, offset: 0, index: 2)
        encBic.setBuffer(hCf, offset: 0, index: 3)
        encBic.setBuffer(horizBuf, offset: 0, index: 4)
        encBic.setBytes(&hp, length: MemoryLayout<BicubicPassParams>.size, index: 5)
        encBic.dispatchThreads(MTLSize(width: geom.width, height: srcH, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))

        encBic.setComputePipelineState(try lib.pso(.bicubicVertPackPillow))
        encBic.setBuffer(horizBuf, offset: 0, index: 0)
        encBic.setBuffer(vXm, offset: 0, index: 1)
        encBic.setBuffer(vCn, offset: 0, index: 2)
        encBic.setBuffer(vCf, offset: 0, index: 3)
        encBic.setBuffer(patchBuf, offset: 0, index: 4)
        encBic.setBytes(&vp, length: MemoryLayout<BicubicPassParams>.size, index: 5)
        encBic.dispatchThreads(MTLSize(width: geom.width, height: geom.height, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        encBic.endEncoding()
        _ = try MetalPipelineLibrary.commitAndWait(cmdBic, stage: "bicubic")

        let gpuPatchPtr = patchBuf.contents().bindMemory(to: Float16.self, capacity: cpuPatchesF32.count)
        for i in 0..<cpuPatchesF32.count {
            XCTAssertEqual(gpuPatchPtr[i], Float16(cpuPatchesF32[i]), "GPU vs CPU bicubic mismatch at \(i)")
        }

        // 2. embed_int8_multimodal_scatter (including OOB token ID safety!) + deepstack_visual_add
        let vocab = 16, S = 6, H = 2048
        var embQ = [Int8](repeating: 0, count: vocab * H)
        var embSc = [Float16](repeating: 0, count: vocab)
        for v in 0..<vocab {
            embSc[v] = Float16(0.01 * Double(v + 1))
            for d in 0..<H { embQ[v * H + d] = Int8(((v * 13 + d * 3) % 200) - 100) }
        }
        let ids: [Int32] = [2, 0, 0, -5, Int32(vocab + 10), 7]
        let imgMap: [Int32] = [-1, 0, -1, -1, -1, -1]
        let audMap: [Int32] = [-1, -1, 0, -1, -1, -1]
        let imgEmb = [Float16](repeating: Float16(1.25), count: H)
        let dsEmb = [Float16](repeating: Float16(0.5), count: H)
        let audEmb = [Float16](repeating: Float16(-2.5), count: H)

        let idBuf = try XCTUnwrap(dev.makeBuffer(bytes: ids, length: ids.count * 4, options: .storageModeShared))
        let eqBuf = try XCTUnwrap(dev.makeBuffer(bytes: embQ, length: embQ.count, options: .storageModeShared))
        let esBuf = try XCTUnwrap(dev.makeBuffer(bytes: embSc, length: embSc.count * 2, options: .storageModeShared))
        let imBuf = try XCTUnwrap(dev.makeBuffer(bytes: imgMap, length: imgMap.count * 4, options: .storageModeShared))
        let ieBuf = try XCTUnwrap(dev.makeBuffer(bytes: imgEmb, length: imgEmb.count * 2, options: .storageModeShared))
        let dsBuf = try XCTUnwrap(dev.makeBuffer(bytes: dsEmb, length: dsEmb.count * 2, options: .storageModeShared))
        let amBuf = try XCTUnwrap(dev.makeBuffer(bytes: audMap, length: audMap.count * 4, options: .storageModeShared))
        let aeBuf = try XCTUnwrap(dev.makeBuffer(bytes: audEmb, length: audEmb.count * 2, options: .storageModeShared))
        let embOut = try XCTUnwrap(dev.makeBuffer(length: S * H * 2, options: .storageModeShared))

        var ep = EmbedParams(S: UInt32(S), H: UInt32(H), vocabSize: UInt32(vocab))
        let cmdEmb = try XCTUnwrap(queue.makeCommandBuffer())
        let encEmb = try XCTUnwrap(cmdEmb.makeComputeCommandEncoder())
        encEmb.setComputePipelineState(try lib.pso(.embedInt8MultimodalScatter))
        encEmb.setBuffer(idBuf, offset: 0, index: 0)
        encEmb.setBuffer(eqBuf, offset: 0, index: 1)
        encEmb.setBuffer(esBuf, offset: 0, index: 2)
        encEmb.setBuffer(imBuf, offset: 0, index: 3)
        encEmb.setBuffer(ieBuf, offset: 0, index: 4)
        encEmb.setBuffer(amBuf, offset: 0, index: 5)
        encEmb.setBuffer(aeBuf, offset: 0, index: 6)
        encEmb.setBuffer(embOut, offset: 0, index: 7)
        encEmb.setBytes(&ep, length: MemoryLayout<EmbedParams>.size, index: 8)
        encEmb.dispatchThreadgroups(MTLSize(width: H / 128, height: S, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        encEmb.setComputePipelineState(try lib.pso(.deepstackVisualAdd))
        encEmb.setBuffer(embOut, offset: 0, index: 0)
        encEmb.setBuffer(imBuf, offset: 0, index: 1)
        encEmb.setBuffer(dsBuf, offset: 0, index: 2)
        encEmb.setBytes(&ep, length: MemoryLayout<EmbedParams>.size, index: 3)
        encEmb.dispatchThreadgroups(MTLSize(width: H / 128, height: S, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        encEmb.endEncoding()
        _ = try MetalPipelineLibrary.commitAndWait(cmdEmb, stage: "embed_and_deepstack")

        let ePtr = embOut.contents().bindMemory(to: Float16.self, capacity: S * H)
        XCTAssertEqual(ePtr[0 * H + 5], Float16(embQ[2 * H + 5]) * embSc[2])
        XCTAssertEqual(ePtr[1 * H + 5], Float16(1.75)) // 1.25 img + 0.5 deepstack
        XCTAssertEqual(ePtr[2 * H + 5], Float16(-2.5)) // audio
        XCTAssertEqual(ePtr[3 * H + 5], Float16(0.0))  // negative OOB id safely zeroed
        XCTAssertEqual(ePtr[4 * H + 5], Float16(0.0))  // >= vocabSize OOB id safely zeroed
        XCTAssertEqual(ePtr[5 * H + 5], Float16(embQ[7 * H + 5]) * embSc[7])

        // 3. layernorm_fp32_to_fp16 at BOTH dim=1024 and dim=4096 (DeepStack!)
        for lnDim in [1024, 4096] {
            let lnN = 4
            var xIn = [Float](repeating: 0, count: lnN * lnDim)
            var wIn = [Float](repeating: 0, count: lnDim)
            var bIn = [Float](repeating: 0, count: lnDim)
            for i in 0..<xIn.count { xIn[i] = Float(sin(Double(i) * 0.03) * 1.5 + 0.3) }
            for d in 0..<lnDim { wIn[d] = Float(0.8 + 0.4 * cos(Double(d) * 0.01)); bIn[d] = Float(sin(Double(d) * 0.02) * 0.1) }

            let xB = try XCTUnwrap(dev.makeBuffer(bytes: xIn, length: xIn.count * 4, options: .storageModeShared))
            let wB = try XCTUnwrap(dev.makeBuffer(bytes: wIn, length: wIn.count * 4, options: .storageModeShared))
            let bB = try XCTUnwrap(dev.makeBuffer(bytes: bIn, length: bIn.count * 4, options: .storageModeShared))
            let oB = try XCTUnwrap(dev.makeBuffer(length: lnN * lnDim * 2, options: .storageModeShared))
            var lnp = LayerNormParams(N: UInt32(lnN), dim: UInt32(lnDim), eps: 1e-6)
            let cmdLN = try XCTUnwrap(queue.makeCommandBuffer())
            let encLN = try XCTUnwrap(cmdLN.makeComputeCommandEncoder())
            encLN.setComputePipelineState(try lib.pso(.layerNormFP32ToFP16))
            encLN.setBuffer(xB, offset: 0, index: 0)
            encLN.setBuffer(wB, offset: 0, index: 1)
            encLN.setBuffer(bB, offset: 0, index: 2)
            encLN.setBuffer(oB, offset: 0, index: 3)
            encLN.setBytes(&lnp, length: MemoryLayout<LayerNormParams>.size, index: 4)
            encLN.dispatchThreadgroups(MTLSize(width: lnN, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            encLN.endEncoding()
            _ = try MetalPipelineLibrary.commitAndWait(cmdLN, stage: "layernorm_\(lnDim)")

            let oPtr = oB.contents().bindMemory(to: Float16.self, capacity: lnN * lnDim)
            var maxLNErr: Float = 0
            for r in 0..<lnN {
                let row = Array(xIn[(r * lnDim)..<((r + 1) * lnDim)])
                let mean = row.reduce(0, +) / Float(lnDim)
                let vari = row.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(lnDim)
                let inv = 1.0 / sqrt(vari + 1e-6)
                for d in 0..<lnDim {
                    let ref = (row[d] - mean) * inv * wIn[d] + bIn[d]
                    maxLNErr = max(maxLNErr, abs(Float(oPtr[r * lnDim + d]) - ref))
                }
            }
            XCTAssertLessThan(maxLNErr, 3e-3, "layernorm dim=\(lnDim) maxErr=\(maxLNErr)")
        }
    }

    // MARK: - FlashAttention-2 Backbone & Tower Windowed Parity

    func testBackboneAndTowerFlashAttention2NoLeakage() throws {
        let dev = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let queue = try XCTUnwrap(dev.makeCommandQueue())
        let lib = try MetalPipelineLibrary(device: dev, warmUpBackbone: false)

        // 1. Backbone packed varlen GQA (16 Q / 8 KV, D=128)
        let segments = [(0, 19), (19, 95), (95, 140)]
        let S = 140, D = 128
        var qH = [Float16](repeating: 0, count: 16 * S * D)
        var kH = [Float16](repeating: 0, count: 8 * S * D)
        var vH = [Float16](repeating: 0, count: 8 * S * D)
        for i in 0..<qH.count { qH[i] = Float16(sin(Double(i) * 0.07) * 0.4) }
        for i in 0..<kH.count { kH[i] = Float16(cos(Double(i) * 0.11) * 0.4) }
        for i in 0..<vH.count { vH[i] = Float16(sin(Double(i) * 0.17) * 0.5) }

        let tiles = VarlenTileDesc.build(segments: segments, blockRows: 32)
        let qBuf = try XCTUnwrap(dev.makeBuffer(bytes: qH, length: qH.count * 2, options: .storageModeShared))
        let kBuf = try XCTUnwrap(dev.makeBuffer(bytes: kH, length: kH.count * 2, options: .storageModeShared))
        let vBuf = try XCTUnwrap(dev.makeBuffer(bytes: vH, length: vH.count * 2, options: .storageModeShared))
        let tBuf = try XCTUnwrap(dev.makeBuffer(bytes: tiles, length: tiles.count * MemoryLayout<VarlenTileDesc>.stride, options: .storageModeShared))
        let outBuf = try XCTUnwrap(dev.makeBuffer(length: S * 2048 * 2, options: .storageModeShared))

        var ap = BackboneAttnParams(S: UInt32(S), numTiles: UInt32(tiles.count), rmsEps: 1e-6)
        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        enc.setComputePipelineState(try lib.pso(.flashAttn2BidirBackbone))
        enc.setBuffer(qBuf, offset: 0, index: 0)
        enc.setBuffer(kBuf, offset: 0, index: 1)
        enc.setBuffer(vBuf, offset: 0, index: 2)
        enc.setBuffer(tBuf, offset: 0, index: 3)
        enc.setBuffer(outBuf, offset: 0, index: 4)
        enc.setBytes(&ap, length: MemoryLayout<BackboneAttnParams>.size, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: tiles.count, height: 16, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
        _ = try MetalPipelineLibrary.commitAndWait(cmd, stage: "flash_attn2_bidir_backbone")

        let outPtr = outBuf.contents().bindMemory(to: Float16.self, capacity: S * 2048)
        let scale = 1.0 / sqrt(Double(D))
        var maxErr: Double = 0
        for (s0, s1) in segments {
            for qh in [0, 7, 15] {
                let kvh = qh >> 1
                for qPos in [s0, (s0 + s1) / 2, s1 - 1] {
                    var scores = [Double](repeating: 0, count: s1 - s0)
                    var mVal = -Double.greatestFiniteMagnitude
                    for kPos in s0..<s1 {
                        var dot: Double = 0
                        for d in 0..<D { dot += Double(qH[(qh * S + qPos) * D + d]) * Double(kH[(kvh * S + kPos) * D + d]) }
                        let sc = dot * scale
                        scores[kPos - s0] = sc
                        mVal = max(mVal, sc)
                    }
                    var sumExp: Double = 0
                    for i in 0..<scores.count { scores[i] = exp(scores[i] - mVal); sumExp += scores[i] }
                    for d in 0..<D {
                        var ref: Double = 0
                        for kPos in s0..<s1 { ref += (scores[kPos - s0] / sumExp) * Double(vH[(kvh * S + kPos) * D + d]) }
                        maxErr = max(maxErr, abs(Double(outPtr[qPos * 2048 + qh * D + d]) - ref))
                    }
                }
            }
        }
        XCTAssertLessThan(maxErr, 2e-3, "Packed varlen FA2 maxErr=\(maxErr)")

        // 2. Tower windowed FA2 (16 heads, D=64, 3 heterogeneous windows)
        let winSegs = [(0, 17), (17, 90), (90, 130)]
        let N = 130, tD = 64
        var tQ = [Float16](repeating: 0, count: 16 * N * tD)
        var tK = [Float16](repeating: 0, count: 16 * N * tD)
        var tV = [Float16](repeating: 0, count: 16 * N * tD)
        for i in 0..<tQ.count {
            tQ[i] = Float16(sin(Double(i) * 0.05) * 0.4)
            tK[i] = Float16(cos(Double(i) * 0.09) * 0.4)
            tV[i] = Float16(sin(Double(i) * 0.13) * 0.5)
        }
        let tTiles = VarlenTileDesc.build(segments: winSegs, blockRows: 32)
        let tqB = try XCTUnwrap(dev.makeBuffer(bytes: tQ, length: tQ.count * 2, options: .storageModeShared))
        let tkB = try XCTUnwrap(dev.makeBuffer(bytes: tK, length: tK.count * 2, options: .storageModeShared))
        let tvB = try XCTUnwrap(dev.makeBuffer(bytes: tV, length: tV.count * 2, options: .storageModeShared))
        let ttB = try XCTUnwrap(dev.makeBuffer(bytes: tTiles, length: tTiles.count * MemoryLayout<VarlenTileDesc>.stride, options: .storageModeShared))
        let toB = try XCTUnwrap(dev.makeBuffer(length: N * 1024 * 2, options: .storageModeShared))

        var tp = TowerAttnParams(N: UInt32(N), numTiles: UInt32(tTiles.count), applyRope: 0)
        let cmdT = try XCTUnwrap(queue.makeCommandBuffer())
        let encT = try XCTUnwrap(cmdT.makeComputeCommandEncoder())
        encT.setComputePipelineState(try lib.pso(.flashAttn2TowerWindowed))
        encT.setBuffer(tqB, offset: 0, index: 0)
        encT.setBuffer(tkB, offset: 0, index: 1)
        encT.setBuffer(tvB, offset: 0, index: 2)
        encT.setBuffer(ttB, offset: 0, index: 3)
        encT.setBuffer(toB, offset: 0, index: 4)
        encT.setBytes(&tp, length: MemoryLayout<TowerAttnParams>.size, index: 5)
        encT.dispatchThreadgroups(MTLSize(width: tTiles.count, height: 16, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        encT.endEncoding()
        _ = try MetalPipelineLibrary.commitAndWait(cmdT, stage: "flash_attn2_tower_windowed")

        let toPtr = toB.contents().bindMemory(to: Float16.self, capacity: N * 1024)
        let tScale = 1.0 / sqrt(Double(tD))
        var maxTowerErr: Double = 0
        for (s0, s1) in winSegs {
            for h in [0, 8, 15] {
                for qPos in [s0, (s0 + s1) / 2, s1 - 1] {
                    var scores = [Double](repeating: 0, count: s1 - s0)
                    var mVal = -Double.greatestFiniteMagnitude
                    for kPos in s0..<s1 {
                        var dot: Double = 0
                        for d in 0..<tD { dot += Double(tQ[(h * N + qPos) * tD + d]) * Double(tK[(h * N + kPos) * tD + d]) }
                        let sc = dot * tScale
                        scores[kPos - s0] = sc
                        mVal = max(mVal, sc)
                    }
                    var sumExp: Double = 0
                    for i in 0..<scores.count { scores[i] = exp(scores[i] - mVal); sumExp += scores[i] }
                    for d in 0..<tD {
                        var ref: Double = 0
                        for kPos in s0..<s1 { ref += (scores[kPos - s0] / sumExp) * Double(tV[(h * N + kPos) * tD + d]) }
                        maxTowerErr = max(maxTowerErr, abs(Double(toPtr[qPos * 1024 + h * tD + d]) - ref))
                    }
                }
            }
        }
        XCTAssertLessThan(maxTowerErr, 2e-3, "Tower windowed FA2 maxErr=\(maxTowerErr)")
    }

    // MARK: - End-to-End Multi-Length Cross-Chip & Compact Parity

    func testCrossChipProfilesAndMultiLengthParityEndToEnd() throws {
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
        let embM5Native = try BidirLMMetalEmbedder(
            bundleDir: Self.repoRoot, weightsURL: Self.q8WeightsURL, tokenizerURL: Self.tokenizerURL,
            profileOverride: .preset(.m5Max, naxMode: .native)
        )
        let embM5Tiled = try BidirLMMetalEmbedder(
            bundleDir: Self.repoRoot, weightsURL: Self.q8WeightsURL, tokenizerURL: Self.tokenizerURL,
            profileOverride: .preset(.m5Max, naxMode: .tiled)
        )

        // Cover short (~12 tok: qmv_batch / NAX m16), medium (~30 tok: m32 / NAX m32),
        // large (~80 tok: m64 / NAX m64), and long (~270 tok: m128 / NAX m128)
        let prompts = [
            "Red.",
            "An image with a red background.",
            Array(repeating: "A crisp studio recording of a violin and cello playing together in harmony.", count: 5).joined(separator: " "),
            Array(repeating: "Modern multimodal representation learning aligns text, vision, and audio into a single cosine space.", count: 16).joined(separator: " "),
        ]

        for p in prompts {
            let rM4 = try embM4.embedText(p)
            let rM1 = try embM1.embedText(p)
            let rM5N = try embM5Native.embedText(p)
            let rM5T = try embM5Tiled.embedText(p)
            XCTAssertGreaterThan(BidirLMMetalEmbedder.cosineSimilarity(rM4.embedding, rM1.embedding), 0.9999, "M4 vs M1 len=\(rM4.seqLen)")
            XCTAssertGreaterThan(BidirLMMetalEmbedder.cosineSimilarity(rM4.embedding, rM5N.embedding), 0.9999, "M4 vs M5-native len=\(rM4.seqLen)")
            XCTAssertGreaterThan(BidirLMMetalEmbedder.cosineSimilarity(rM4.embedding, rM5T.embedding), 0.9999, "M4 vs M5-tiled len=\(rM4.seqLen)")
        }

        // Repeat bit-equality
        let q1 = prompts[1]
        let q2 = "A deep bass sound."
        let rM4 = try embM4.embedText(q1)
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

    // MARK: - Video Temporal Bicubic Pack, Batched Towers, Video E2E, and Swift 6 Async Concurrency

    func testVideoTemporalBicubicPackGPUVsCPUBitExact() throws {
        let dev = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let q = try XCTUnwrap(dev.makeCommandQueue())
        let lib = try MetalPipelineLibrary(device: dev, warmUpBackbone: false)

        // 3 odd frames (100x70) -> 2 temporal slices: slice 0 pairs (f0, f1), slice 1 duplicates f2
        let srcW = 100, srcH = 70
        let vGeom = try VideoGeometry.smartResize(numFrames: 3, width: srcW, height: srcH)
        XCTAssertEqual(vGeom.temporalSlices, 2)
        let frames: [[UInt8]] = (0..<3).map { f in
            (0..<(srcW * srcH * 3)).map { i in UInt8((i * (f + 3) + f * 41) & 0xFF) }
        }
        let cpuPatches = try VideoPreprocess.preprocessToPatches(
            framesRGB: frames, inWidth: srcW, inHeight: srcH, geometry: vGeom
        )

        let hc = ImagePreprocess.precomputeCoeffs(inSize: srcW, outSize: vGeom.width)
        let vc = ImagePreprocess.precomputeCoeffs(inSize: srcH, outSize: vGeom.height)
        let horizB = try MetalPipelineLibrary.makeBufferChecked(device: dev, length: srcH * vGeom.width * 3, options: .storageModePrivate, label: "t.vhoriz")
        let patchB = try MetalPipelineLibrary.makeBufferChecked(device: dev, length: vGeom.numPatches * 1536 * 2, options: .storageModeShared, label: "t.vpatches")
        let hxB = dev.makeBuffer(bytes: hc.xmins.map { Int32($0) }, length: vGeom.width * 4, options: .storageModeShared)!
        let hnB = dev.makeBuffer(bytes: hc.counts.map { Int32($0) }, length: vGeom.width * 4, options: .storageModeShared)!
        let hfB = dev.makeBuffer(bytes: hc.coeffs, length: hc.coeffs.count * 4, options: .storageModeShared)!
        let vxB = dev.makeBuffer(bytes: vc.xmins.map { Int32($0) }, length: vGeom.height * 4, options: .storageModeShared)!
        let vnB = dev.makeBuffer(bytes: vc.counts.map { Int32($0) }, length: vGeom.height * 4, options: .storageModeShared)!
        let vfB = dev.makeBuffer(bytes: vc.coeffs, length: vc.coeffs.count * 4, options: .storageModeShared)!
        let rgbBufs = frames.map { dev.makeBuffer(bytes: $0, length: $0.count, options: .storageModeShared)! }

        let cb = try XCTUnwrap(q.makeCommandBuffer())
        let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
        let psoH = try lib.pso(.bicubicHorizPillow)
        let psoV = try lib.pso(.bicubicVertPackPillow)

        func runFrame(_ fIdx: Int, patchOffset: Int, temporalSlot: UInt32) {
            var hp = BicubicPassParams(inSize: UInt32(srcW), outSize: UInt32(vGeom.width), otherDim: UInt32(srcH), ksize: UInt32(hc.ksize), patchW: UInt32(vGeom.patchW), patchH: UInt32(vGeom.patchH))
            var vp = BicubicPassParams(inSize: UInt32(srcH), outSize: UInt32(vGeom.height), otherDim: UInt32(vGeom.width), ksize: UInt32(vc.ksize), patchW: UInt32(vGeom.patchW), patchH: UInt32(vGeom.patchH), patchOffset: UInt32(patchOffset), temporalSlot: temporalSlot)
            enc.setComputePipelineState(psoH)
            enc.setBuffer(rgbBufs[fIdx], offset: 0, index: 0)
            enc.setBuffer(hxB, offset: 0, index: 1); enc.setBuffer(hnB, offset: 0, index: 2); enc.setBuffer(hfB, offset: 0, index: 3)
            enc.setBuffer(horizB, offset: 0, index: 4)
            enc.setBytes(&hp, length: MemoryLayout<BicubicPassParams>.size, index: 5)
            enc.dispatchThreads(MTLSize(width: vGeom.width, height: srcH, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))

            enc.setComputePipelineState(psoV)
            enc.setBuffer(horizB, offset: 0, index: 0)
            enc.setBuffer(vxB, offset: 0, index: 1); enc.setBuffer(vnB, offset: 0, index: 2); enc.setBuffer(vfB, offset: 0, index: 3)
            enc.setBuffer(patchB, offset: 0, index: 4)
            enc.setBytes(&vp, length: MemoryLayout<BicubicPassParams>.size, index: 5)
            enc.dispatchThreads(MTLSize(width: vGeom.width, height: vGeom.height, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        }

        // Slice 0: f0 -> t=0, f1 -> t=1; Slice 1: f2 -> both t=0 and t=1
        runFrame(0, patchOffset: 0, temporalSlot: 0)
        runFrame(1, patchOffset: 0, temporalSlot: 1)
        runFrame(2, patchOffset: vGeom.patchesPerSlice, temporalSlot: 2)
        enc.endEncoding()
        _ = try MetalPipelineLibrary.commitAndWait(cb, stage: "testVideoTemporalBicubicPack")

        let gotPtr = patchB.contents().bindMemory(to: Float16.self, capacity: cpuPatches.count)
        var maxDiff: Float = 0
        for i in 0..<cpuPatches.count {
            maxDiff = max(maxDiff, abs(Float(gotPtr[i]) - Float(Float16(cpuPatches[i]))))
        }
        XCTAssertEqual(maxDiff, 0.0, "GPU video temporal bicubic+pack must be bit-exact vs CPU FP16 reference")
    }

    func testBatchedVisionAndAudioTowersMatchSingleItemParity() throws {
        try XCTSkipUnless(FileManager.default.fileExists(atPath: Self.q8WeightsURL.path))
        try XCTSkipUnless(FileManager.default.fileExists(atPath: Self.tokenizerURL.path))

        let emb = try BidirLMMetalEmbedder(
            bundleDir: Self.repoRoot, weightsURL: Self.q8WeightsURL, tokenizerURL: Self.tokenizerURL
        )

        // 4 distinct-size images batched through ONE Vision Tower pass
        let imgDims: [(Int, Int, UInt8, UInt8, UInt8)] = [
            (256, 256, 210, 40, 40),
            (320, 240, 40, 200, 60),
            (224, 224, 40, 60, 215),
            (384, 256, 220, 180, 40),
        ]
        let imgInputs = imgDims.map { (w, h, r, g, b) -> BidirLMMetalEmbedder.ImageInput in
            var rgb = [UInt8](repeating: 0, count: w * h * 3)
            for i in 0..<(w * h) { rgb[i * 3] = r; rgb[i * 3 + 1] = g; rgb[i * 3 + 2] = b }
            return .init(rgb: rgb, width: w, height: h)
        }
        let imgSingles = try imgInputs.map { try emb.embedImage($0) }
        let imgBatch = try emb.embedBatch(imgInputs.map { .image($0) })
        for i in 0..<imgInputs.count {
            let cos = BidirLMMetalEmbedder.cosineSimilarity(imgSingles[i].embedding, imgBatch[i].embedding)
            XCTAssertGreaterThan(cos, 0.9999, "Batched Vision item \(i) drifted vs single (cos=\(cos))")
        }

        // 4 mixed-duration audio clips (explicitly mixing <1s and >1s clips) batched through ONE Audio Transformer pass
        let audDurs: [(Double, Double)] = [(0.6, 220.0), (1.5, 440.0), (2.3, 880.0), (3.8, 1760.0)]
        let audInputs = audDurs.map { (dur, freq) -> BidirLMMetalEmbedder.AudioInput in
            let n = Int(16_000.0 * dur)
            let wav = (0..<n).map { k in Float(sin(2.0 * Double.pi * freq * Double(k) / 16_000.0)) }
            return .init(samples16k: wav)
        }
        let audSingles = try audInputs.map { try emb.embedAudio($0) }
        let audBatch = try emb.embedBatch(audInputs.map { .audio($0) })
        for i in 0..<audInputs.count {
            let cos = BidirLMMetalEmbedder.cosineSimilarity(audSingles[i].embedding, audBatch[i].embedding)
            XCTAssertGreaterThan(cos, 0.9999, "Batched Audio item \(i) drifted vs single (cos=\(cos))")
        }

        // Mixed pre-encoded image + raw image + raw video + raw audio in one packed batch
        let preImg = try emb.encodeImage(imgInputs[0])
        let vidFrames = [imgInputs[0].rgb, imgInputs[0].rgb, imgInputs[0].rgb, imgInputs[0].rgb]
        let vidIn = try BidirLMMetalEmbedder.VideoInput(framesRGB: vidFrames, width: 256, height: 256, fps: 2.0)
        let vidSingle = try emb.embedVideo(vidIn)
        let mixedBatch = try emb.embedBatch([
            .encodedImage(preImg),
            .image(imgInputs[1]),
            .video(vidIn),
            .audio(audInputs[0]),
        ])
        XCTAssertGreaterThan(BidirLMMetalEmbedder.cosineSimilarity(imgSingles[0].embedding, mixedBatch[0].embedding), 0.9999)
        XCTAssertGreaterThan(BidirLMMetalEmbedder.cosineSimilarity(imgSingles[1].embedding, mixedBatch[1].embedding), 0.9999)
        XCTAssertGreaterThan(BidirLMMetalEmbedder.cosineSimilarity(vidSingle.embedding, mixedBatch[2].embedding), 0.9999)
        XCTAssertGreaterThan(BidirLMMetalEmbedder.cosineSimilarity(audSingles[0].embedding, mixedBatch[3].embedding), 0.9999)
    }

    func testVideoEndToEndEncodedReuseAndAsyncConcurrency() async throws {
        try XCTSkipUnless(FileManager.default.fileExists(atPath: Self.q8WeightsURL.path))
        try XCTSkipUnless(FileManager.default.fileExists(atPath: Self.tokenizerURL.path))

        // 1. Load embedder via async API off MainActor/cooperative pool
        let emb = try await BidirLMMetalEmbedder.loadAsync(
            bundleDir: Self.repoRoot, weightsURL: Self.q8WeightsURL, tokenizerURL: Self.tokenizerURL
        )

        // 2. Build a 4-frame red video and verify encodeVideo + embedVideo(encoded:) == embedVideo(raw)
        var redFrame = [UInt8](repeating: 0, count: 256 * 256 * 3)
        var blueFrame = [UInt8](repeating: 0, count: 256 * 256 * 3)
        for i in 0..<(256 * 256) {
            redFrame[i * 3] = 220; redFrame[i * 3 + 1] = 30; redFrame[i * 3 + 2] = 30
            blueFrame[i * 3] = 30; blueFrame[i * 3 + 1] = 30; blueFrame[i * 3 + 2] = 220
        }
        let redVid = try BidirLMMetalEmbedder.VideoInput(framesRGB: [redFrame, redFrame, redFrame, redFrame], width: 256, height: 256, fps: 2.0)
        let blueVid = try BidirLMMetalEmbedder.VideoInput(framesRGB: [blueFrame, blueFrame, blueFrame, blueFrame], width: 256, height: 256, fps: 2.0)

        let rawRed = try await emb.embedVideoAsync(redVid)
        let encRed = try await emb.encodeVideoAsync(redVid)
        let reusedRed = try await emb.embedVideoAsync(encoded: encRed)
        XCTAssertEqual(rawRed.embedding, reusedRed.embedding, "Pre-encoded video reuse must be bit-identical to raw embedVideo")

        let rawBlue = try await emb.embedVideoAsync(blueVid)
        let tRed = try await emb.embedTextAsync("A video with a red background.")
        let tBlue = try await emb.embedTextAsync("A video with a blue background.")
        XCTAssertGreaterThan(
            BidirLMMetalEmbedder.cosineSimilarity(tRed.embedding, rawRed.embedding),
            BidirLMMetalEmbedder.cosineSimilarity(tRed.embedding, rawBlue.embedding)
        )
        XCTAssertGreaterThan(
            BidirLMMetalEmbedder.cosineSimilarity(tBlue.embedding, rawBlue.embedding),
            BidirLMMetalEmbedder.cosineSimilarity(tBlue.embedding, rawRed.embedding)
        )

        // 3. Concurrent TaskGroup stress + releaseTransientMemoryAsync interleaving
        let expectedRed = tRed.embedding
        let expectedBlue = tBlue.embedding
        try await withThrowingTaskGroup(of: (Int, [Float]).self) { group in
            for i in 0..<8 {
                let text = (i % 2 == 0) ? "A video with a red background." : "A video with a blue background."
                group.addTask {
                    let r = try await emb.embedTextAsync(text)
                    return (i, r.embedding)
                }
            }
            group.addTask {
                try await emb.releaseTransientMemoryAsync(resetBackboneArena: false)
                return (-1, [])
            }
            for try await (idx, vec) in group where idx >= 0 {
                let ref = (idx % 2 == 0) ? expectedRed : expectedBlue
                XCTAssertEqual(vec, ref, "Concurrent async embed \(idx) corrupted output")
            }
        }

        // 4. Cooperative Task cancellation before GPU dispatch
        let cancelledTask = Task {
            try await Task.sleep(nanoseconds: 50_000_000)
            return try await emb.embedTextAsync("Should be cancelled")
        }
        cancelledTask.cancel()
        do {
            _ = try await cancelledTask.value
            XCTFail("Expected CancellationError")
        } catch is CancellationError {
            // Expected
        }
    }
}
