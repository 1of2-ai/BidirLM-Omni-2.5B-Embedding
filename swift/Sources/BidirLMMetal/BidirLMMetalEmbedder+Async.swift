import Foundation

/// Native Swift 6 `async`/`await` concurrency surface for `BidirLMMetalEmbedder`.
///
/// All blocking work (mmap/tokenizer init, CPU media preprocessing, Metal lock acquisition,
/// and GPU `waitUntilCompleted`) executes on a dedicated GCD worker queue rather than Swift's
/// cooperative thread pool, preventing MainActor stalls and cooperative-executor starvation.
/// Every method supports cooperative `Task` cancellation before dispatching GPU work.
extension BidirLMMetalEmbedder {
    private static let asyncWorkerQueue = DispatchQueue(
        label: "com.bidirlm.metal.async-worker",
        qos: .userInitiated,
        attributes: .concurrent
    )

    private static func runOffCooperativePool<T: Sendable>(
        _ body: @escaping @Sendable () throws -> T
    ) async throws -> T {
        try Task.checkCancellation()
        return try await withCheckedThrowingContinuation { continuation in
            Self.asyncWorkerQueue.async {
                if Task.isCancelled {
                    continuation.resume(throwing: CancellationError())
                    return
                }
                do {
                    let result = try body()
                    continuation.resume(returning: result)
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    /// Asynchronously initialize an embedder from a release bundle or explicit weight/tokenizer URLs
    /// without blocking the MainActor or Swift's cooperative thread pool.
    public static func loadAsync(
        bundleDir: URL,
        weightsURL: URL? = nil,
        tokenizerURL: URL? = nil,
        profileOverride: MetalDeviceProfile? = nil,
        naxMode: MetalDeviceProfile.NAXKernelMode = .auto
    ) async throws -> BidirLMMetalEmbedder {
        try await runOffCooperativePool {
            try BidirLMMetalEmbedder(
                bundleDir: bundleDir,
                weightsURL: weightsURL,
                tokenizerURL: tokenizerURL,
                profileOverride: profileOverride,
                naxMode: naxMode
            )
        }
    }

    // MARK: - Async Tower Pre-Encoding

    public func encodeImageAsync(_ input: ImageInput) async throws -> EncodedImageBuffer {
        try await Self.runOffCooperativePool { [self] in
            try self.encodeImage(input)
        }
    }

    public func encodeVideoAsync(_ input: VideoInput) async throws -> EncodedVideoBuffer {
        try await Self.runOffCooperativePool { [self] in
            try self.encodeVideo(input)
        }
    }

    public func encodeAudioAsync(_ input: AudioInput) async throws -> EncodedAudioBuffer {
        try await Self.runOffCooperativePool { [self] in
            try self.encodeAudio(input)
        }
    }

    // MARK: - Async Embedding API

    public func embedTextAsync(
        _ text: String,
        prompt: String? = nil,
        normalize: Bool = false
    ) async throws -> EmbeddingResult {
        try await Self.runOffCooperativePool { [self] in
            try self.embedText(text, prompt: prompt, normalize: normalize)
        }
    }

    public func embedImageAsync(
        _ input: ImageInput,
        normalize: Bool = false
    ) async throws -> EmbeddingResult {
        try await Self.runOffCooperativePool { [self] in
            try self.embedImage(input, normalize: normalize)
        }
    }

    public func embedImageAsync(
        encoded: EncodedImageBuffer,
        normalize: Bool = false
    ) async throws -> EmbeddingResult {
        try await Self.runOffCooperativePool { [self] in
            try self.embedImage(encoded: encoded, normalize: normalize)
        }
    }

    public func embedVideoAsync(
        _ input: VideoInput,
        normalize: Bool = false
    ) async throws -> EmbeddingResult {
        try await Self.runOffCooperativePool { [self] in
            try self.embedVideo(input, normalize: normalize)
        }
    }

    public func embedVideoAsync(
        encoded: EncodedVideoBuffer,
        normalize: Bool = false
    ) async throws -> EmbeddingResult {
        try await Self.runOffCooperativePool { [self] in
            try self.embedVideo(encoded: encoded, normalize: normalize)
        }
    }

    public func embedAudioAsync(
        _ input: AudioInput,
        normalize: Bool = false
    ) async throws -> EmbeddingResult {
        try await Self.runOffCooperativePool { [self] in
            try self.embedAudio(input, normalize: normalize)
        }
    }

    public func embedAudioAsync(
        encoded: EncodedAudioBuffer,
        normalize: Bool = false
    ) async throws -> EmbeddingResult {
        try await Self.runOffCooperativePool { [self] in
            try self.embedAudio(encoded: encoded, normalize: normalize)
        }
    }

    public func embedMultimodalAsync(
        _ parts: [MultimodalPart],
        prompt: String? = nil,
        normalize: Bool = false
    ) async throws -> EmbeddingResult {
        try await Self.runOffCooperativePool { [self] in
            try self.embedMultimodal(parts, prompt: prompt, normalize: normalize)
        }
    }

    public func embedBatchAsync(
        _ requests: [EmbedRequest],
        normalize: Bool = false
    ) async throws -> [EmbeddingResult] {
        try await Self.runOffCooperativePool { [self] in
            try self.embedBatch(requests, normalize: normalize)
        }
    }

    /// Asynchronously reclaim transient Vision/Audio scratch buffers (and optionally shrink backbone arena).
    public func releaseTransientMemoryAsync(resetBackboneArena: Bool = false) async throws {
        try await Self.runOffCooperativePool { [self] in
            try self.releaseTransientMemory(resetBackboneArena: resetBackboneArena)
        }
    }
}
