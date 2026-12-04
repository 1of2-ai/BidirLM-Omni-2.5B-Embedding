import Accelerate
import AVFoundation
import Foundation

/// Pure-Swift + Accelerate Whisper 128-bin log-mel spectrogram extractor and audio loader/resampler
/// matching HuggingFace `WhisperFeatureExtractor` (`sr=16000, n_fft=400, hop_length=160, n_mels=128`)
/// and `BidirLMOmniAudioEncoder` chunk geometry.
public enum WhisperMel {
    public static let sampleRate = 16_000
    public static let nFFT = 400
    public static let hopLength = 160
    public static let nFreqBins = nFFT / 2 + 1 // 201
    public static let nMels = 128
    public static let convChunkFrames = 200 // n_window * 2 = 200 (2.0s)

    public enum AudioError: Error, LocalizedError, Equatable {
        case cannotLoadAudio(String)
        case resampleFailed(String)
        case invalidSampleRate(Int)
        case invalidMelShape(melCount: Int, numFrames: Int)
        case emptyAudio

        public var errorDescription: String? {
            switch self {
            case .cannotLoadAudio(let msg): return "Failed to load audio: \(msg)"
            case .resampleFailed(let msg): return "Failed to resample audio to 16 kHz: \(msg)"
            case .invalidSampleRate(let sr): return "Sample rate must be positive (got \(sr))"
            case .invalidMelShape(let count, let frames):
                return "Invalid log-mel buffer: expected \(nMels * frames) elements for numFrames=\(frames), got \(count)"
            case .emptyAudio: return "Audio waveform is empty"
            }
        }
    }

    /// Output sequence length after the 3 stride-2 `Conv2d(k=3, s=2, p=1)` layers in `BidirLMOmniAudioEncoder`.
    @inline(__always)
    public static func featExtractOutputLength(_ melFrames: Int) -> Int {
        guard melFrames > 0 else { return 0 }
        let l1 = (melFrames - 1) / 2 + 1
        let l2 = (l1 - 1) / 2 + 1
        return (l2 - 1) / 2 + 1
    }

    /// Exact number of output audio tokens produced by `BidirLMOmniAudioEncoder` for `melFrames` input frames.
    @inline(__always)
    public static func numAudioTokens(melFrames: Int) -> Int {
        guard melFrames > 0 else { return 0 }
        let nChunks = (melFrames + convChunkFrames - 1) / convChunkFrames
        let rem = melFrames % convChunkFrames
        if rem == 0 {
            return nChunks * featExtractOutputLength(convChunkFrames)
        }
        return (nChunks - 1) * featExtractOutputLength(convChunkFrames) + featExtractOutputLength(rem)
    }

    /// Chunk lengths `[chunk_0, ..., chunk_{C-1}]` (each in `1...200`) and post-CNN valid lengths per chunk.
    public static func chunkLayout(melFrames: Int) throws -> (chunkFrames: [Int], afterCnnPerChunk: [Int], maxAfterCnn: Int, totalTokens: Int) {
        guard melFrames > 0 else { throw AudioError.emptyAudio }
        let nChunks = (melFrames + convChunkFrames - 1) / convChunkFrames
        var frames = [Int](repeating: convChunkFrames, count: nChunks)
        let rem = melFrames % convChunkFrames
        if rem != 0 {
            frames[nChunks - 1] = rem
        }
        let after = frames.map { featExtractOutputLength($0) }
        let maxAfter = after.max() ?? 0
        let totalTokens = after.reduce(0, +)
        return (frames, after, maxAfter, totalTokens)
    }

    // Precomputed static DFT basis + Slaney mel filterbank (computed once in Float64, stored in Float32 for vDSP_mmul)
    private struct Tables: Sendable {
        let hann: [Float]          // [400]
        let cosBasis: [Float]      // [201 * 400] row-major (freq x time)
        let sinBasis: [Float]      // [201 * 400] row-major (freq x time)
        let melFiltersT: [Float]   // [128 * 201] row-major (mel x freq)
    }

    private static let tables: Tables = {
        // 1. Periodic Hann window matching `torch.hann_window(400)`
        var hann = [Float](repeating: 0, count: nFFT)
        for n in 0..<nFFT {
            hann[n] = Float(0.5 * (1.0 - cos(2.0 * Double.pi * Double(n) / Double(nFFT))))
        }

        // 2. Exact 400-point DFT cos/sin basis [201, 400] with Hann window pre-multiplied
        var cosBasis = [Float](repeating: 0, count: nFreqBins * nFFT)
        var sinBasis = [Float](repeating: 0, count: nFreqBins * nFFT)
        let twoPiOverN = 2.0 * Double.pi / Double(nFFT)
        for k in 0..<nFreqBins {
            let row = k * nFFT
            for n in 0..<nFFT {
                let angle = twoPiOverN * Double(k * n)
                let w = Double(hann[n])
                cosBasis[row + n] = Float(w * cos(angle))
                sinBasis[row + n] = Float(-w * sin(angle))
            }
        }

        // 3. Exact Slaney mel filterbank matching `transformers.audio_utils.mel_filter_bank`
        func hzToMelSlaney(_ f: Double) -> Double {
            let minLogHz = 1000.0
            let minLogMel = 15.0
            let logStep = 27.0 / log(6.4)
            return f >= minLogHz ? (minLogMel + log(f / minLogHz) * logStep) : (3.0 * f / 200.0)
        }
        func melToHzSlaney(_ m: Double) -> Double {
            let minLogHz = 1000.0
            let minLogMel = 15.0
            let logStep = log(6.4) / 27.0
            return m >= minLogMel ? (minLogHz * exp(logStep * (m - minLogMel))) : (200.0 * m / 3.0)
        }

        let melMin = hzToMelSlaney(0.0)
        let melMax = hzToMelSlaney(Double(sampleRate) / 2.0)
        var filterFreqs = [Double](repeating: 0, count: nMels + 2)
        for i in 0..<(nMels + 2) {
            let m = melMin + (melMax - melMin) * Double(i) / Double(nMels + 1)
            filterFreqs[i] = melToHzSlaney(m)
        }
        var fftFreqs = [Double](repeating: 0, count: nFreqBins)
        for k in 0..<nFreqBins {
            fftFreqs[k] = (Double(sampleRate) / 2.0) * Double(k) / Double(nFreqBins - 1)
        }

        var melFiltersT = [Float](repeating: 0, count: nMels * nFreqBins)
        for m in 0..<nMels {
            let fLeft = filterFreqs[m]
            let fCenter = filterFreqs[m + 1]
            let fRight = filterFreqs[m + 2]
            let dDown = fCenter - fLeft
            let dUp = fRight - fCenter
            let enorm = 2.0 / (fRight - fLeft)
            let row = m * nFreqBins
            for k in 0..<nFreqBins {
                let f = fftFreqs[k]
                let lower = (f - fLeft) / dDown
                let upper = (fRight - f) / dUp
                let val = max(0.0, min(lower, upper)) * enorm
                melFiltersT[row + k] = Float(val)
            }
        }
        return Tables(hann: hann, cosBasis: cosBasis, sinBasis: sinBasis, melFiltersT: melFiltersT)
    }()

    /// Compute Whisper 128-bin log-mel spectrogram `[128, T]` (row-major: `mel[bin * T + frame]`)
    /// from mono 16 kHz Float32 samples, matching `WhisperFeatureExtractor` to `~1e-5`.
    public static func extractLogMel(samples16k: [Float]) throws -> (mel: [Float], numFrames: Int) {
        let L = samples16k.count
        guard L > 0 else { throw AudioError.emptyAudio }

        let pad = nFFT / 2 // 200
        let paddedLen = L + 2 * pad
        var padded = [Float](repeating: 0, count: paddedLen)

        @inline(__always)
        func reflectIndex(_ idx: Int) -> Int {
            if L == 1 { return 0 }
            var i = idx
            while i < 0 || i >= L {
                if i < 0 { i = -i }
                if i >= L { i = 2 * (L - 1) - i }
            }
            return i
        }
        for i in 0..<pad {
            padded[i] = samples16k[reflectIndex(i - pad)]
        }
        for i in 0..<L {
            padded[pad + i] = samples16k[i]
        }
        for i in 0..<pad {
            padded[pad + L + i] = samples16k[reflectIndex(L + i)]
        }

        let totalStftFrames = (paddedLen - nFFT) / hopLength + 1
        let T = max(1, totalStftFrames - 1)

        var framesMat = [Float](repeating: 0, count: nFFT * T)
        padded.withUnsafeBufferPointer { pPtr in
            framesMat.withUnsafeMutableBufferPointer { fPtr in
                for t in 0..<T {
                    let start = t * hopLength
                    for n in 0..<nFFT {
                        fPtr[n * T + t] = pPtr[start + n]
                    }
                }
            }
        }

        var re = [Float](repeating: 0, count: nFreqBins * T)
        var im = [Float](repeating: 0, count: nFreqBins * T)
        let tab = Self.tables
        vDSP_mmul(
            tab.cosBasis, 1,
            framesMat, 1,
            &re, 1,
            vDSP_Length(nFreqBins), vDSP_Length(T), vDSP_Length(nFFT)
        )
        vDSP_mmul(
            tab.sinBasis, 1,
            framesMat, 1,
            &im, 1,
            vDSP_Length(nFreqBins), vDSP_Length(T), vDSP_Length(nFFT)
        )

        var power = [Float](repeating: 0, count: nFreqBins * T)
        let nElem = vDSP_Length(nFreqBins * T)
        vDSP_vsq(re, 1, &power, 1, nElem)
        var imSq = [Float](repeating: 0, count: nFreqBins * T)
        vDSP_vsq(im, 1, &imSq, 1, nElem)
        vDSP_vadd(power, 1, imSq, 1, &power, 1, nElem)

        var mel = [Float](repeating: 0, count: nMels * T)
        vDSP_mmul(
            tab.melFiltersT, 1,
            power, 1,
            &mel, 1,
            vDSP_Length(nMels), vDSP_Length(T), vDSP_Length(nFreqBins)
        )

        var maxVal: Float = -Float.greatestFiniteMagnitude
        let totalMel = nMels * T
        for i in 0..<totalMel {
            let v = log10f(max(mel[i], 1e-10))
            mel[i] = v
            if v > maxVal { maxVal = v }
        }
        let floorVal = maxVal - 8.0
        for i in 0..<totalMel {
            mel[i] = (max(mel[i], floorVal) + 4.0) * 0.25
        }
        return (mel, T)
    }

    /// Pack `[128, T]` mel spectrogram into chunked `[numChunks, 128, maxChunkFrames]` Float16 (zero-padded tail chunk)
    /// matching `BidirLMOmniAudioEncoder.forward`.
    public static func packChunksFP16(mel: [Float], numFrames: Int) throws -> (
        chunksFP16: [Float16],
        numChunks: Int,
        chunkFrames: [Int],
        afterCnnPerChunk: [Int],
        maxAfterCnn: Int,
        totalTokens: Int
    ) {
        guard numFrames > 0, mel.count == nMels * numFrames else {
            throw AudioError.invalidMelShape(melCount: mel.count, numFrames: numFrames)
        }
        let layout = try chunkLayout(melFrames: numFrames)
        let nChunks = layout.chunkFrames.count
        let maxChunkFrames = layout.chunkFrames.max() ?? 0
        var out = [Float16](repeating: 0, count: nChunks * nMels * maxChunkFrames)
        var frameOffset = 0
        for c in 0..<nChunks {
            let cLen = layout.chunkFrames[c]
            let chunkBase = c * nMels * maxChunkFrames
            for m in 0..<nMels {
                let srcRow = m * numFrames + frameOffset
                let dstRow = chunkBase + m * maxChunkFrames
                for t in 0..<cLen {
                    out[dstRow + t] = Float16(mel[srcRow + t])
                }
            }
            frameOffset += cLen
        }
        return (out, nChunks, layout.chunkFrames, layout.afterCnnPerChunk, layout.maxAfterCnn, layout.totalTokens)
    }

    /// Load mono 16 kHz Float32 samples from any audio file (WAV/M4A/MP3/FLAC/AIFF), reading the
    /// complete stream in chunks so VBR/compressed or long files never truncate.
    public static func loadAudio16k(from url: URL) throws -> [Float] {
        // Fast exact PCM16 WAV path when file is already 16 kHz mono PCM16 (bit-exact with Python wave)
        if let fast = tryFastLoadPCM16WAV16k(url: url) {
            return fast
        }
        let file: AVAudioFile
        do {
            file = try AVAudioFile(forReading: url)
        } catch {
            throw AudioError.cannotLoadAudio("\(url.path): \(error.localizedDescription)")
        }

        let srcFmt = file.processingFormat
        let chCount = Int(srcFmt.channelCount)
        guard chCount > 0 else { throw AudioError.cannotLoadAudio("Zero audio channels") }

        let chunkCap: AVAudioFrameCount = 65_536
        guard let chunkBuf = AVAudioPCMBuffer(pcmFormat: srcFmt, frameCapacity: chunkCap) else {
            throw AudioError.cannotLoadAudio("Failed to allocate PCM read buffer")
        }

        var mono = [Float]()
        if file.length > 0 {
            mono.reserveCapacity(Int(min(file.length, 16_000 * 600)))
        }
        let invCh = 1.0 / Float(chCount)

        while true {
            chunkBuf.frameLength = 0
            do {
                try file.read(into: chunkBuf, frameCount: chunkCap)
            } catch {
                // AVAudioFile may signal EOF via an error once framePosition reaches length on some codecs
                if !mono.isEmpty && file.framePosition >= file.length {
                    break
                }
                throw AudioError.cannotLoadAudio("\(url.path): \(error.localizedDescription)")
            }
            let n = Int(chunkBuf.frameLength)
            if n == 0 { break }
            guard let chData = chunkBuf.floatChannelData else {
                throw AudioError.cannotLoadAudio("Non-float processing format")
            }
            let startIdx = mono.count
            mono.append(contentsOf: repeatElement(0, count: n))
            if chCount == 1 {
                mono.withUnsafeMutableBufferPointer { dst in
                    _ = memcpy(dst.baseAddress!.advanced(by: startIdx), chData[0], n * MemoryLayout<Float>.size)
                }
            } else {
                for c in 0..<chCount {
                    let ptr = chData[c]
                    for i in 0..<n {
                        mono[startIdx + i] += ptr[i] * invCh
                    }
                }
            }
        }

        guard !mono.isEmpty else { throw AudioError.emptyAudio }
        return try resampleTo16k(samples: mono, sampleRate: Int(srcFmt.sampleRate.rounded()))
    }

    /// Resample mono Float32 samples from `sampleRate` to 16 kHz using `AVAudioConverter` (streaming loop
    /// until `.endOfStream`, preventing truncation on long clips while trimming resampler tail to match `librosa`).
    public static func resampleTo16k(samples: [Float], sampleRate: Int) throws -> [Float] {
        guard !samples.isEmpty else { throw AudioError.emptyAudio }
        guard sampleRate > 0 else { throw AudioError.invalidSampleRate(sampleRate) }
        if sampleRate == Self.sampleRate {
            return samples
        }
        guard let inFmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(sampleRate), channels: 1, interleaved: false),
              let outFmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(Self.sampleRate), channels: 1, interleaved: false),
              let converter = AVAudioConverter(from: inFmt, to: outFmt)
        else {
            throw AudioError.resampleFailed("Failed to create AVAudioConverter \(sampleRate) -> 16000")
        }
        converter.sampleRateConverterQuality = AVAudioQuality.max.rawValue
        converter.sampleRateConverterAlgorithm = AVSampleRateConverterAlgorithm_Mastering

        let inChunkSize = 65_536
        let outChunkCap: AVAudioFrameCount = 65_536
        guard let inBuf = AVAudioPCMBuffer(pcmFormat: inFmt, frameCapacity: AVAudioFrameCount(inChunkSize)),
              let outBuf = AVAudioPCMBuffer(pcmFormat: outFmt, frameCapacity: outChunkCap)
        else {
            throw AudioError.resampleFailed("Failed to allocate resampler buffers")
        }

        let expectedOut = max(1, Int(round(Double(samples.count) * Double(Self.sampleRate) / Double(sampleRate))))
        var result = [Float]()
        result.reserveCapacity(expectedOut + 1024)

        nonisolated(unsafe) var inputOffset = 0
        let totalIn = samples.count

        while true {
            outBuf.frameLength = 0
            var convError: NSError?
            let status = converter.convert(to: outBuf, error: &convError) { _, outStatus in
                if inputOffset >= totalIn {
                    outStatus.pointee = .endOfStream
                    return nil
                }
                let take = min(inChunkSize, totalIn - inputOffset)
                inBuf.frameLength = AVAudioFrameCount(take)
                samples.withUnsafeBufferPointer { src in
                    _ = memcpy(
                        inBuf.floatChannelData![0],
                        src.baseAddress!.advanced(by: inputOffset),
                        take * MemoryLayout<Float>.size
                    )
                }
                inputOffset += take
                outStatus.pointee = .haveData
                return inBuf
            }
            if let convError {
                throw AudioError.resampleFailed(convError.localizedDescription)
            }
            let produced = Int(outBuf.frameLength)
            if produced > 0 {
                let dstStart = result.count
                result.append(contentsOf: repeatElement(0, count: produced))
                result.withUnsafeMutableBufferPointer { dst in
                    _ = memcpy(dst.baseAddress!.advanced(by: dstStart), outBuf.floatChannelData![0], produced * MemoryLayout<Float>.size)
                }
            }
            if status == .endOfStream || status == .error {
                break
            }
            if produced == 0 && inputOffset >= totalIn {
                break
            }
        }

        guard !result.isEmpty else { throw AudioError.resampleFailed("Converter produced zero samples") }
        if result.count > expectedOut {
            result.removeSubrange(expectedOut..<result.count)
        }
        return result
    }

    private static func tryFastLoadPCM16WAV16k(url: URL) -> [Float]? {
        guard url.pathExtension.lowercased() == "wav",
              let data = try? Data(contentsOf: url),
              data.count >= 44,
              String(data: data[0..<4], encoding: .ascii) == "RIFF",
              String(data: data[8..<12], encoding: .ascii) == "WAVE"
        else { return nil }

        var offset = 12
        var channels: UInt16 = 0
        var sr: UInt32 = 0
        var bitsPerSample: UInt16 = 0
        var audioFormat: UInt16 = 0
        var pcmRange: Range<Int>?

        while offset + 8 <= data.count {
            let chunkId = String(data: data[offset..<(offset + 4)], encoding: .ascii) ?? ""
            let chunkSize = Int(data.subdata(in: (offset + 4)..<(offset + 8)).withUnsafeBytes { $0.load(as: UInt32.self).littleEndian })
            let bodyStart = offset + 8
            let bodyEnd = min(bodyStart + chunkSize, data.count)
            if chunkId == "fmt " && bodyEnd - bodyStart >= 16 {
                data.subdata(in: bodyStart..<(bodyStart + 16)).withUnsafeBytes { raw in
                    audioFormat = raw.load(fromByteOffset: 0, as: UInt16.self).littleEndian
                    channels = raw.load(fromByteOffset: 2, as: UInt16.self).littleEndian
                    sr = raw.load(fromByteOffset: 4, as: UInt32.self).littleEndian
                    bitsPerSample = raw.load(fromByteOffset: 14, as: UInt16.self).littleEndian
                }
            } else if chunkId == "data" {
                pcmRange = bodyStart..<bodyEnd
            }
            offset = bodyStart + chunkSize + (chunkSize & 1)
        }

        guard audioFormat == 1, channels == 1, sr == 16_000, bitsPerSample == 16, let r = pcmRange else {
            return nil
        }
        let nSamples = (r.upperBound - r.lowerBound) / 2
        var out = [Float](repeating: 0, count: nSamples)
        let invScale: Float = 1.0 / 32768.0
        data[r].withUnsafeBytes { raw in
            let ptr = raw.bindMemory(to: Int16.self)
            for i in 0..<nSamples {
                out[i] = Float(Int16(littleEndian: ptr[i])) * invScale
            }
        }
        return out
    }
}
