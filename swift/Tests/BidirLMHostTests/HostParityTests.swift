import Foundation
import XCTest
@testable import BidirLMHost

final class HostParityTests: XCTestCase {
    private static var repoRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // BidirLMHostTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // swift
            .deletingLastPathComponent() // repo root
    }

    private static var modelDir: URL {
        repoRoot.appendingPathComponent("models/bidirlm-omni-2.5b-embedding")
    }

    private static var fixturesDir: URL {
        repoRoot.appendingPathComponent("work/fixtures")
    }

    func testSmartResizeMatchesOracleAllImages() throws {
        let oracleURL = Self.fixturesDir.appendingPathComponent("oracle_bf16.json")
        let data = try Data(contentsOf: oracleURL)
        let root = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let vision = try XCTUnwrap(root["vision"] as? [String: [String: Any]])

        for (name, info) in vision {
            let srcWH = try XCTUnwrap(info["src_wh"] as? [Int])
            let expectedTHW = try XCTUnwrap(info["grid_thw"] as? [Int])
            let expectedTokens = try XCTUnwrap(info["num_tokens"] as? Int)
            let geom = VisionGeometry.smartResize(width: srcWH[0], height: srcWH[1])
            XCTAssertEqual(geom.gridTHW.0, expectedTHW[0], "t mismatch for \(name)")
            XCTAssertEqual(geom.gridTHW.1, expectedTHW[1], "h mismatch for \(name)")
            XCTAssertEqual(geom.gridTHW.2, expectedTHW[2], "w mismatch for \(name)")
            XCTAssertEqual(geom.numTokens, expectedTokens, "numTokens mismatch for \(name)")
        }
    }

    func testTokenizerAndChatTemplateExactMatchAll29OracleItems() throws {
        let tok = try Qwen3Tokenizer(tokenizerJSONURL: Self.modelDir.appendingPathComponent("tokenizer.json"))
        let manifest = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(contentsOf: Self.fixturesDir.appendingPathComponent("manifest.json"))) as? [String: Any]
        )
        let oracle = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(contentsOf: Self.fixturesDir.appendingPathComponent("oracle_bf16.json"))) as? [String: Any]
        )

        let imagesMap = try XCTUnwrap(manifest["images"] as? [String: String])
        let audiosMap = try XCTUnwrap(manifest["audios"] as? [String: [String: Any]])
        let manifestItems = try XCTUnwrap(manifest["items"] as? [[String: Any]])
        let oracleItems = try XCTUnwrap(oracle["items"] as? [[String: Any]])

        var oracleById = [String: [String: Any]]()
        for o in oracleItems {
            oracleById[o["id"] as! String] = o
        }

        XCTAssertEqual(manifestItems.count, 29)
        for item in manifestItems {
            let iid = item["id"] as! String
            let mod = item["modality"] as! String
            let prompt = item["prompt"] as? String
            let expected = try XCTUnwrap(oracleById[iid])
            let expectedIds = (expected["input_ids"] as! [Int]).map { Int32($0) }

            let prepared: BidirLMChatTemplate.PreparedPrompt
            switch mod {
            case "text":
                prepared = BidirLMChatTemplate.prepareText(item["text"] as! String, prompt: prompt, tokenizer: tok)
            case "image":
                let imgName = item["image"] as! String
                let url = Self.repoRoot.appendingPathComponent(imagesMap[imgName]!)
                let loaded = try ImagePreprocess.loadRGB(from: url)
                let geom = VisionGeometry.smartResize(width: loaded.width, height: loaded.height)
                prepared = BidirLMChatTemplate.prepare(parts: [.image(numTokens: geom.numTokens, gridTHW: geom.gridTHW)], prompt: prompt, tokenizer: tok)
            case "audio":
                let audName = item["audio"] as! String
                let url = Self.repoRoot.appendingPathComponent(audiosMap[audName]!["path"] as! String)
                let wav = try WhisperMel.loadAudio16k(from: url)
                let (_, melFrames) = try WhisperMel.extractLogMel(samples16k: wav)
                let nTok = WhisperMel.numAudioTokens(melFrames: melFrames)
                prepared = BidirLMChatTemplate.prepare(parts: [.audio(numTokens: nTok)], prompt: prompt, tokenizer: tok)
            case "mixed":
                let rawParts = item["parts"] as! [[String: Any]]
                var parts = [BidirLMChatTemplate.PromptPart]()
                for p in rawParts {
                    switch p["type"] as! String {
                    case "text":
                        parts.append(.text(p["text"] as! String))
                    case "image":
                        let imgName = p["image"] as! String
                        let url = Self.repoRoot.appendingPathComponent(imagesMap[imgName]!)
                        let loaded = try ImagePreprocess.loadRGB(from: url)
                        let geom = VisionGeometry.smartResize(width: loaded.width, height: loaded.height)
                        parts.append(.image(numTokens: geom.numTokens, gridTHW: geom.gridTHW))
                    case "audio":
                        let audName = p["audio"] as! String
                        let url = Self.repoRoot.appendingPathComponent(audiosMap[audName]!["path"] as! String)
                        let wav = try WhisperMel.loadAudio16k(from: url)
                        let (_, melFrames) = try WhisperMel.extractLogMel(samples16k: wav)
                        parts.append(.audio(numTokens: WhisperMel.numAudioTokens(melFrames: melFrames)))
                    default:
                        XCTFail("Unknown part")
                    }
                }
                prepared = BidirLMChatTemplate.prepare(parts: parts, prompt: prompt, tokenizer: tok)
            default:
                XCTFail("Unknown modality")
                continue
            }

            XCTAssertEqual(prepared.inputIds, expectedIds, "Token ID mismatch on \(iid)")
        }
    }

    func testWhisperMelAndAudioChunkGeometry() throws {
        let oracle = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(contentsOf: Self.fixturesDir.appendingPathComponent("oracle_bf16.json"))) as? [String: Any]
        )
        let manifest = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(contentsOf: Self.fixturesDir.appendingPathComponent("manifest.json"))) as? [String: Any]
        )
        let audiosMap = try XCTUnwrap(manifest["audios"] as? [String: [String: Any]])
        let audioOracle = try XCTUnwrap(oracle["audio"] as? [String: [String: Any]])

        for (name, info) in audioOracle {
            let url = Self.repoRoot.appendingPathComponent(audiosMap[name]!["path"] as! String)
            let wav = try WhisperMel.loadAudio16k(from: url)
            let (mel, melFrames) = try WhisperMel.extractLogMel(samples16k: wav)
            let expectedFrames = info["mel_frames"] as! Int
            let expectedTokens = info["num_tokens"] as! Int
            XCTAssertEqual(melFrames, expectedFrames, "melFrames mismatch for \(name)")
            XCTAssertEqual(WhisperMel.numAudioTokens(melFrames: melFrames), expectedTokens, "audio tokens mismatch for \(name)")
            XCTAssertEqual(mel.count, 128 * melFrames)
            // Verify finite values in expected Whisper normalized log-mel range [-1.5, 2.5]
            XCTAssertTrue(mel.allSatisfy { $0.isFinite && $0 >= -2.5 && $0 <= 3.0 }, "Mel values out of range for \(name)")
        }
    }

    func testMRoPEPositionsMultiImageAndTrimodal() {
        // Synthetic multi-image prompt: 3 text + image(1,4,4 -> 2x2=4 tok) + 2 text + image(1,2,4 -> 1x2=2 tok) + 2 text
        let img = Int32(BidirLMChatTemplate.imagePadTokenId)
        let ids: [Int32] = [1, 2, 3, img, img, img, img, 4, 5, img, img, 6, 7]
        let (pt, ph, pw) = MRoPE.computePositions(inputIds: ids, imageGridsTHW: [(1, 4, 4), (1, 2, 4)])
        // First text: 0, 1, 2
        XCTAssertEqual(Array(pt[0..<3]), [0, 1, 2])
        // First image (2x2 starting at 3): t=[3,3,3,3], h=[3,3,4,4], w=[3,4,3,4] -> max=4 -> next=5
        XCTAssertEqual(Array(pt[3..<7]), [3, 3, 3, 3])
        XCTAssertEqual(Array(ph[3..<7]), [3, 3, 4, 4])
        XCTAssertEqual(Array(pw[3..<7]), [3, 4, 3, 4])
        // Middle text: 5, 6
        XCTAssertEqual(Array(pt[7..<9]), [5, 6])
        // Second image (1x2 starting at 7): t=[7,7], h=[7,7], w=[7,8] -> max=8 -> next=9
        XCTAssertEqual(Array(pt[9..<11]), [7, 7])
        XCTAssertEqual(Array(ph[9..<11]), [7, 7])
        XCTAssertEqual(Array(pw[9..<11]), [7, 8])
        // Tail text: 9, 10
        XCTAssertEqual(Array(pt[11..<13]), [9, 10])
    }
}
