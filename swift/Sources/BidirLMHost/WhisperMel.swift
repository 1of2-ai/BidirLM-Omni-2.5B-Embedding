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
    public static let attnWindowChunks = 2  // n_window_infer / (n_window * 2) = 400 / 200 = 2

    public enum AudioError: Error, LocalizedError {
        case cannotLoadAudio(String)
        case resampleFailed(String)
        case emptyAudio

        public var errorDescription: String? {
            switch self {
            case .cannotLoadAudio(let msg): return "Failed to load audio: \(msg)"
            case .resampleFailed(let msg): return "Failed to resample audio to 16 kHz: \(msg)"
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
    /// Note: upstream computes `aftercnn_lens = _get_feat_extract_output_lengths(feature_lens)` for `cu_seqlens`,
    /// while chunks are split at 200 frames (`25` tokens per full chunk + `featExtractOutputLength(rem)` for tail)!
    /// Both match `chunks` because `200 -> 100 -> 50 -> 25`, and `featExtractOutputLength(200*k + r) == 25*k + featExtractOutputLength(r)`!
    @inline(__always)
    public static func numAudioTokens(melFrames: Int) -> Int {
        let nChunks = (melFrames + convChunkFrames - 1) / convChunkFrames
        guard nChunks > 0 else { return 0 }
        let rem = melFrames % convChunkFrames
        if rem == 0 {
            return nChunks * featExtractOutputLength(convChunkFrames)
        }
        return (nChunks - 1) * featExtractOutputLength(convChunkFrames) + featExtractOutputLength(rem)
    }

    /// Chunk lengths `[chunk_0, ..., chunk_{C-1}]` (each in `1...200`) and post-CNN valid lengths per chunk.
    public static func chunkLayout(melFrames: Int) -> (chunkFrames: [Int], afterCnnPerChunk: [Int], maxAfterCnn: Int, totalTokens: Int, windowStarts: [Int]) {
        precondition(melFrames > 0)
        let nChunks = (melFrames + convChunkFrames - 1) / convChunkFrames
        var frames = [Int](repeating: convChunkFrames, count: nChunks)
        let rem = melFrames % convChunkFrames
        if rem != 0 {
            frames[nChunks - 1] = rem
        }
        let after = frames.map { featExtractOutputLength($0) }
        let maxAfter = after.max() ?? 0
        let totalTokens = after.reduce(0, +)

        // Exact mirror of `modeling_bidirlm_omni.py` lines 355-362:
        // window_aftercnn = padded_mask_after_cnn.shape[-1] * (n_window_infer // (n_window * 2))
        let winSize = max(1, maxAfter * attnWindowChunks)
        var starts = [0]
        var remaining = totalTokens
        while remaining > 0 {
            let take = min(remaining, winSize)
            starts.append(starts.last! + take)
            remaining -= take
        }
        return (frames, after, maxAfter, totalTokens, starts)
    }

    // Precomputed static DFT basis + Slaney mel filterbank (computed once in Float64, stored in Float32 for cblas_sgemm)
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

        // 2. Exact 400-point DFT cos/sin basis [201, 400] with Hann window pre-multiplied!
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

        // melFiltersT: [128, 201] row-major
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

        // Exact PyTorch reflect padding for 1D tensor of length L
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

        // torch.stft produces (L / hop) + 1 frames, then Whisper drops the last frame -> T = L / hop (min 1)
        let totalStftFrames = (paddedLen - nFFT) / hopLength + 1
        let T = max(1, totalStftFrames - 1)

        // Assemble frames matrix X [nFFT=400, T] row-major (row = sample in frame, col = frame index)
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

        // Exact 400-pt windowed DFT via AMX-accelerated BLAS:
        // Re [201, T] = cosBasis [201, 400] @ framesMat [400, T]
        // Im [201, T] = sinBasis [201, 400] @ framesMat [400, T]
        var re = [Float](repeating: 0, count: nFreqBins * T)
        var im = [Float](repeating: 0, count: nFreqBins * T)
        let tab = Self.tables
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans,
            Int32(nFreqBins), Int32(T), Int32(nFFT),
            1.0, tab.cosBasis, Int32(nFFT),
            framesMat, Int32(T),
            0.0, &re, Int32(T)
        )
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans,
            Int32(nFreqBins), Int32(T), Int32(nFFT),
            1.0, tab.sinBasis, Int32(nFFT),
            framesMat, Int32(T),
            0.0, &im, Int32(T)
        )

        // Power spectrum |X|^2 = Re^2 + Im^2 [201, T]
        var power = [Float](repeating: 0, count: nFreqBins * T)
        let nElem = vDSP_Length(nFreqBins * T)
        vDSP_vsq(re, 1, &power, 1, nElem)
        var imSq = [Float](repeating: 0, count: nFreqBins * T)
        vDSP_vsq(im, 1, &imSq, 1, nElem)
        vDSP_vadd(power, 1, imSq, 1, &power, 1, nElem)

        // Mel projection: mel [128, T] = melFiltersT [128, 201] @ power [201, T]
        var mel = [Float](repeating: 0, count: nMels * T)
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans,
            Int32(nMels), Int32(T), Int32(nFreqBins),
            1.0, tab.melFiltersT, Int32(nFreqBins),
            power, Int32(T),
            0.0, &mel, Int32(T)
        )

        // log10(max(mel, 1e-10)), dynamic range clamp (max - 8.0), scale (x + 4.0) / 4.0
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

    /// Pack `[128, T]` mel spectrogram into chunked `[numChunks, 128, 200]` Float16 (zero-padded tail chunk)
    /// matching `BidirLMOmniAudioEncoder.forward` lines 328-335!
    public static func packChunksFP16(mel: [Float], numFrames: Int) -> (chunksFP16: [Float16], numChunks: Int, chunkFrames: [Int], afterCnnPerChunk: [Int], maxAfterCnn: Int, totalTokens: Int, windowStarts: [Int]) {
        let layout = chunkLayout(melFrames: numFrames)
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
        return (out, nChunks, layout.chunkFrames, layout.afterCnnPerChunk, layout.maxAfterCnn, layout.totalTokens, layout.windowStarts)
    }

    /// Load mono 16 kHz Float32 samples from any audio file (WAV/M4A/MP3/FLAC/AIFF), resampling if needed.
    public static func loadAudio16k(from url: URL) throws -> [Float] {
        // Fast exact PCM16 WAV path when file is already 16 kHz mono PCM16 (bit-exact with Python wave!)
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
        let srcFrames = AVAudioFrameCount(file.length)
        guard srcFrames > 0 else { throw AudioError.emptyAudio }

        guard let srcBuf = AVAudioPCMBuffer(pcmFormat: srcFmt, frameCapacity: srcFrames) else {
            throw AudioError.cannotLoadAudio("Failed to allocate PCM buffer")
        }
        try file.read(into: srcBuf)

        // Mix down to mono float32 at source sample rate
        let n = Int(srcBuf.frameLength)
        guard let chData = srcBuf.floatChannelData else {
            throw AudioError.cannotLoadAudio("Non-float processing format")
        }
        let chCount = Int(srcFmt.channelCount)
        var mono = [Float](repeating: 0, count: n)
        if chCount == 1 {
            memcpy(&mono, chData[0], n * MemoryLayout<Float>.size)
        } else {
            let inv = 1.0 / Float(chCount)
            for c in 0..<chCount {
                let ptr = chData[c]
                for i in 0..<n { mono[i] += ptr[i] * inv }
            }
        }
        return try resampleTo16k(samples: mono, sampleRate: Int(srcFmt.sampleRate.rounded()))
    }

    /// Resample mono Float32 samples from `sampleRate` to 16 kHz using `AVAudioConverter` (high quality).
    public static func resampleTo16k(samples: [Float], sampleRate: Int) throws -> [Float] {
        guard !samples.isEmpty else { throw AudioError.emptyAudio }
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

        let inCount = AVAudioFrameCount(samples.count)
        guard let inBuf = AVAudioPCMBuffer(pcmFormat: inFmt, frameCapacity: inCount) else {
            throw AudioError.resampleFailed("Failed to allocate input buffer")
        }
        inBuf.frameLength = inCount
        memcpy(inBuf.floatChannelData![0], samples, samples.count * MemoryLayout<Float>.size)

        let expectedOut = Int(round(Double(samples.count) * Double(Self.sampleRate) / Double(sampleRate)))
        let outCap = AVAudioFrameCount(expectedOut + 1024)
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: outFmt, frameCapacity: outCap) else {
            throw AudioError.resampleFailed("Failed to allocate output buffer")
        }

        nonisolated(unsafe) var provided = false
        var convError: NSError?
        converter.convert(to: outBuf, error: &convError) { _, outStatus in
            if provided {
                outStatus.pointee = .endOfStream
                return nil
            }
            provided = true
            outStatus.pointee = .haveData
            return inBuf
        }
        if let convError {
            throw AudioError.resampleFailed(convError.localizedDescription)
        }
        let outCount = min(Int(outBuf.frameLength), max(1, expectedOut))
        var result = [Float](repeating: 0, count: outCount)
        memcpy(&result, outBuf.floatChannelData![0], outCount * MemoryLayout<Float>.size)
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
