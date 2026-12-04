import CoreGraphics
import Foundation
import ImageIO

/// Dynamic image geometry matching `Qwen2VLImageProcessor` (`patch=16, merge=2, factor=32`,
/// `shortest_edge=65536`, `longest_edge=1048576`).
public struct VisionGeometry: Sendable, Hashable, Codable {
    public enum GeometryError: Error, LocalizedError, Equatable {
        case invalidDimensions(width: Int, height: Int, factor: Int)

        public var errorDescription: String? {
            switch self {
            case .invalidDimensions(let w, let h, let f):
                return "VisionGeometry requires positive width/height divisible by \(f) (got \(w)x\(h))"
            }
        }
    }

    public let width: Int
    public let height: Int

    public static let patchSize = 16
    public static let spatialMergeSize = 2
    public static let temporalPatchSize = 2
    public static let factor = patchSize * spatialMergeSize // 32
    public static let defaultMinPixels = 65_536
    public static let defaultMaxPixels = 1_048_576
    public static let numGridPerSide = 48 // sqrt(2304)

    public init(width: Int, height: Int) {
        precondition(width > 0 && height > 0 && width % Self.factor == 0 && height % Self.factor == 0)
        self.width = width
        self.height = height
    }

    public init(validatingWidth width: Int, height: Int) throws {
        guard width > 0, height > 0, width % Self.factor == 0, height % Self.factor == 0 else {
            throw GeometryError.invalidDimensions(width: width, height: height, factor: Self.factor)
        }
        self.width = width
        self.height = height
    }

    public var patchH: Int { height / Self.patchSize }
    public var patchW: Int { width / Self.patchSize }
    public var gridH: Int { height / Self.factor }
    public var gridW: Int { width / Self.factor }
    public var numPatches: Int { patchH * patchW }
    public var numTokens: Int { gridH * gridW }
    public var gridTHW: (Int, Int, Int) { (1, patchH, patchW) }

    /// Exact mirror of `transformers.models.qwen2_vl.image_processing_qwen2_vl.smart_resize`.
    public static func smartResize(
        width: Int,
        height: Int,
        factor: Int = VisionGeometry.factor,
        minPixels: Int = VisionGeometry.defaultMinPixels,
        maxPixels: Int = VisionGeometry.defaultMaxPixels
    ) -> VisionGeometry {
        let h = Double(max(height, 1))
        let w = Double(max(width, 1))
        let f = Double(factor)
        var hBar = Int((h / f).rounded(.toNearestOrEven)) * factor
        var wBar = Int((w / f).rounded(.toNearestOrEven)) * factor
        if hBar * wBar > maxPixels {
            let beta = sqrt((h * w) / Double(maxPixels))
            hBar = max(factor, Int(floor(h / beta / f)) * factor)
            wBar = max(factor, Int(floor(w / beta / f)) * factor)
        } else if hBar * wBar < minPixels {
            let beta = sqrt(Double(minPixels) / (h * w))
            hBar = Int(ceil(h * beta / f)) * factor
            wBar = Int(ceil(w * beta / f)) * factor
        }
        return VisionGeometry(width: max(factor, wBar), height: max(factor, hBar))
    }
}

/// Bit-exact Swift mirror of Pillow `Resample.c` 22-bit fixed-point BICUBIC resizer,
/// Qwen3-VL merge-block-major patch packer (`[4*Gh*Gw, 1536]`), dynamic bilinear pos-embed
/// interpolation (`fast_pos_embed_interpolate`), and 2D vision RoPE (`rot_pos_emb`).
public enum ImagePreprocess {
    public enum ImageError: Error, LocalizedError, Equatable {
        case cannotLoadImage(String)
        case cannotExtractRGB
        case invalidDimensions(width: Int, height: Int, byteCount: Int)

        public var errorDescription: String? {
            switch self {
            case .cannotLoadImage(let p): return "Failed to load image at \(p)"
            case .cannotExtractRGB: return "Failed to extract RGBA/RGB pixels from CGImage"
            case .invalidDimensions(let w, let h, let n):
                return "Invalid RGB image buffer: \(w)x\(h) requires \(w * h * 3) bytes, got \(n)"
            }
        }
    }

    @inline(__always)
    private static func bicubicFilter(_ xIn: Double) -> Double {
        let x = abs(xIn)
        if x < 1.0 {
            return ((1.5 * x - 2.5) * x) * x + 1.0
        }
        if x < 2.0 {
            return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
        }
        return 0.0
    }

    public struct CoeffTable: Sendable {
        public let xmins: [Int]
        public let counts: [Int]
        public let ksize: Int
        public let coeffs: [Int32] // [outSize * ksize]
    }

    public static func precomputeCoeffs(inSize: Int, outSize: Int) -> CoeffTable {
        let scale = Double(inSize) / Double(outSize)
        let fscale = max(scale, 1.0)
        let support = 2.0 * fscale
        let ksize = Int(ceil(support)) * 2 + 1
        var xmins = [Int](repeating: 0, count: outSize)
        var counts = [Int](repeating: 0, count: outSize)
        var coeffs = [Int32](repeating: 0, count: outSize * ksize)
        let scaleFixed = Double(1 << 22)

        var ww = [Double](repeating: 0, count: ksize)
        for xx in 0..<outSize {
            let center = (Double(xx) + 0.5) * scale
            let xmin = max(Int(floor(center - support + 0.5)), 0)
            let xmax = min(Int(floor(center + support + 0.5)), inSize)
            let count = xmax - xmin
            xmins[xx] = xmin
            counts[xx] = count
            var ss = 0.0
            for i in 0..<count {
                let w = bicubicFilter((Double(i + xmin) - center + 0.5) / fscale)
                ww[i] = w
                ss += w
            }
            let base = xx * ksize
            for i in 0..<count {
                let v = ss != 0.0 ? (ww[i] / ss) : 0.0
                if v >= 0.0 {
                    coeffs[base + i] = Int32((v * scaleFixed).rounded(.toNearestOrEven))
                } else {
                    coeffs[base + i] = -Int32((-v * scaleFixed).rounded(.toNearestOrEven))
                }
            }
        }
        return CoeffTable(xmins: xmins, counts: counts, ksize: ksize, coeffs: coeffs)
    }

    /// Resize interleaved uint8 RGB `[inH * inW * 3]` to `[outH * outW * 3]` bit-exact with Pillow BICUBIC.
    public static func resizeBicubicPillowExact(
        rgb: [UInt8],
        inWidth: Int,
        inHeight: Int,
        outWidth: Int,
        outHeight: Int
    ) -> [UInt8] {
        precondition(inWidth > 0 && inHeight > 0 && outWidth > 0 && outHeight > 0)
        precondition(rgb.count == inWidth * inHeight * 3)
        let half: Int64 = 1 << 21

        let inter: [UInt8]
        if inWidth != outWidth {
            let h = precomputeCoeffs(inSize: inWidth, outSize: outWidth)
            var buf = [UInt8](repeating: 0, count: inHeight * outWidth * 3)
            rgb.withUnsafeBufferPointer { srcPtr in
                buf.withUnsafeMutableBufferPointer { dstPtr in
                    for yy in 0..<inHeight {
                        let srcRow = yy * inWidth * 3
                        let dstRow = yy * outWidth * 3
                        for xx in 0..<outWidth {
                            let xmin = h.xmins[xx]
                            let cnt = h.counts[xx]
                            let cBase = xx * h.ksize
                            var rAcc: Int64 = half
                            var gAcc: Int64 = half
                            var bAcc: Int64 = half
                            for i in 0..<cnt {
                                let w = Int64(h.coeffs[cBase + i])
                                let p = srcRow + (xmin + i) * 3
                                rAcc &+= Int64(srcPtr[p]) &* w
                                gAcc &+= Int64(srcPtr[p + 1]) &* w
                                bAcc &+= Int64(srcPtr[p + 2]) &* w
                            }
                            let d = dstRow + xx * 3
                            dstPtr[d] = UInt8(clamping: rAcc >> 22)
                            dstPtr[d + 1] = UInt8(clamping: gAcc >> 22)
                            dstPtr[d + 2] = UInt8(clamping: bAcc >> 22)
                        }
                    }
                }
            }
            inter = buf
        } else {
            inter = rgb
        }

        if inHeight != outHeight {
            let v = precomputeCoeffs(inSize: inHeight, outSize: outHeight)
            var out = [UInt8](repeating: 0, count: outHeight * outWidth * 3)
            inter.withUnsafeBufferPointer { srcPtr in
                out.withUnsafeMutableBufferPointer { dstPtr in
                    let rowStride = outWidth * 3
                    for yy in 0..<outHeight {
                        let ymin = v.xmins[yy]
                        let cnt = v.counts[yy]
                        let cBase = yy * v.ksize
                        let dstRow = yy * rowStride
                        for xx in 0..<outWidth {
                            let xOff = xx * 3
                            var rAcc: Int64 = half
                            var gAcc: Int64 = half
                            var bAcc: Int64 = half
                            for i in 0..<cnt {
                                let w = Int64(v.coeffs[cBase + i])
                                let p = (ymin + i) * rowStride + xOff
                                rAcc &+= Int64(srcPtr[p]) &* w
                                gAcc &+= Int64(srcPtr[p + 1]) &* w
                                bAcc &+= Int64(srcPtr[p + 2]) &* w
                            }
                            let d = dstRow + xOff
                            dstPtr[d] = UInt8(clamping: rAcc >> 22)
                            dstPtr[d + 1] = UInt8(clamping: gAcc >> 22)
                            dstPtr[d + 2] = UInt8(clamping: bAcc >> 22)
                        }
                    }
                }
            }
            return out
        }
        return inter
    }

    /// CPU reference patch packer `[numPatches, 1536]` Float32 matching `Qwen2VLImageProcessor` (`mean=0.5, std=0.5`).
    public static func preprocessToPatches(
        rgb: [UInt8],
        inWidth: Int,
        inHeight: Int,
        geometry: VisionGeometry
    ) -> [Float] {
        let resized = resizeBicubicPillowExact(
            rgb: rgb, inWidth: inWidth, inHeight: inHeight,
            outWidth: geometry.width, outHeight: geometry.height
        )
        let n = geometry.numPatches
        var patches = [Float](repeating: 0, count: n * 1536)
        let gridW = geometry.gridW
        for y in 0..<geometry.height {
            let gh = y >> 5
            let mh = (y >> 4) & 1
            let py = y & 15
            let rowOff = y * geometry.width * 3
            for x in 0..<geometry.width {
                let gw = x >> 5
                let mw = (x >> 4) & 1
                let px = x & 15
                let patchIdx = ((gh * gridW + gw) * 4) + (mh * 2 + mw)
                let pBase = patchIdx * 1536
                let pixOff = py * 16 + px
                let sOff = rowOff + x * 3
                let r = (Float(resized[sOff]) * (1.0 / 255.0) - 0.5) * 2.0
                let g = (Float(resized[sOff + 1]) * (1.0 / 255.0) - 0.5) * 2.0
                let b = (Float(resized[sOff + 2]) * (1.0 / 255.0) - 0.5) * 2.0
                patches[pBase + 0 + pixOff] = r
                patches[pBase + 256 + pixOff] = r
                patches[pBase + 512 + pixOff] = g
                patches[pBase + 768 + pixOff] = g
                patches[pBase + 1024 + pixOff] = b
                patches[pBase + 1280 + pixOff] = b
            }
        }
        return patches
    }

    /// Dynamic bilinear pos-embed interpolation tables `[N * 4]` in merge-block-major order,
    /// matching `BidirLMOmniVisionModel.fast_pos_embed_interpolate` for arbitrary `(patchH, patchW)`.
    public static func bilinearPosEmbedTables(geometry: VisionGeometry) -> (indices: [Int32], weights: [Float]) {
        let h = geometry.patchH
        let w = geometry.patchW
        let n = h * w
        let side = VisionGeometry.numGridPerSide
        let maxSide = Float(side - 1)

        var hIdxs = [Float](repeating: 0, count: h)
        var wIdxs = [Float](repeating: 0, count: w)
        for i in 0..<h { hIdxs[i] = h > 1 ? Float(i) * maxSide / Float(h - 1) : 0 }
        for j in 0..<w { wIdxs[j] = w > 1 ? Float(j) * maxSide / Float(w - 1) : 0 }

        var outIdx = [Int32](repeating: 0, count: n * 4)
        var outW = [Float](repeating: 0, count: n * 4)

        let gh = geometry.gridH
        let gw = geometry.gridW
        var cursor = 0
        for bh in 0..<gh {
            for bw in 0..<gw {
                for mh in 0..<2 {
                    let r = bh * 2 + mh
                    let hf = hIdxs[r]
                    let hFloor = Int(hf)
                    let hCeil = min(hFloor + 1, side - 1)
                    let dh = hf - Float(hFloor)
                    let baseH = hFloor * side
                    let baseHCeil = hCeil * side
                    for mw in 0..<2 {
                        let c = bw * 2 + mw
                        let wf = wIdxs[c]
                        let wFloor = Int(wf)
                        let wCeil = min(wFloor + 1, side - 1)
                        let dw = wf - Float(wFloor)

                        let o = cursor * 4
                        outIdx[o + 0] = Int32(baseH + wFloor)
                        outIdx[o + 1] = Int32(baseH + wCeil)
                        outIdx[o + 2] = Int32(baseHCeil + wFloor)
                        outIdx[o + 3] = Int32(baseHCeil + wCeil)

                        outW[o + 0] = (1.0 - dh) * (1.0 - dw)
                        outW[o + 1] = (1.0 - dh) * dw
                        outW[o + 2] = dh * (1.0 - dw)
                        outW[o + 3] = dh * dw
                        cursor += 1
                    }
                }
            }
        }
        return (outIdx, outW)
    }

    /// Dynamic 2D Vision RoPE tables `[N * 64]` Float32 matching `BidirLMOmniVisionModel.rot_pos_emb`.
    public static func visionRotaryCosSin(geometry: VisionGeometry) -> (cos: [Float], sin: [Float]) {
        let h = geometry.patchH
        let w = geometry.patchW
        let n = h * w
        let maxHW = max(h, w)
        let rotDim = 32 // head_dim / 2 = 64 / 2
        let halfRot = 16
        let theta: Double = 10_000.0

        var invFreq = [Float](repeating: 0, count: halfRot)
        for f in 0..<halfRot {
            invFreq[f] = Float(1.0 / pow(theta, Double(2 * f) / Double(rotDim)))
        }
        var freqTable = [Float](repeating: 0, count: maxHW * halfRot)
        for p in 0..<maxHW {
            let pf = Float(p)
            for f in 0..<halfRot {
                freqTable[p * halfRot + f] = pf * invFreq[f]
            }
        }

        var cosOut = [Float](repeating: 1, count: n * 64)
        var sinOut = [Float](repeating: 0, count: n * 64)
        let gh = geometry.gridH
        let gw = geometry.gridW
        var cursor = 0
        for bh in 0..<gh {
            for bw in 0..<gw {
                for mh in 0..<2 {
                    let row = bh * 2 + mh
                    let rBase = row * halfRot
                    for mw in 0..<2 {
                        let col = bw * 2 + mw
                        let cBase = col * halfRot
                        let o = cursor * 64
                        for f in 0..<halfRot {
                            let ar = freqTable[rBase + f]
                            let ac = freqTable[cBase + f]
                            let cr = cosf(ar), sr = sinf(ar)
                            let cc = cosf(ac), sc = sinf(ac)
                            cosOut[o + f] = cr
                            cosOut[o + halfRot + f] = cc
                            cosOut[o + 32 + f] = cr
                            cosOut[o + 32 + halfRot + f] = cc
                            sinOut[o + f] = sr
                            sinOut[o + halfRot + f] = sc
                            sinOut[o + 32 + f] = sr
                            sinOut[o + 32 + halfRot + f] = sc
                        }
                        cursor += 1
                    }
                }
            }
        }
        return (cosOut, sinOut)
    }

    /// Decode an image file (PNG/JPEG/WebP/HEIC) into interleaved uint8 RGB `(rgb, width, height)`.
    ///
    /// When `applyExifOrientation` is `true` (default), honors `kCGImagePropertyOrientation` so
    /// rotated camera photos (JPEG/HEIC) embed upright. PNGs without EXIF tags take the direct path.
    public static func loadRGB(
        from url: URL,
        applyExifOrientation: Bool = true
    ) throws -> (rgb: [UInt8], width: Int, height: Int) {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cg = CGImageSourceCreateImageAtIndex(src, 0, nil)
        else {
            throw ImageError.cannotLoadImage(url.path)
        }
        var orientation: CGImagePropertyOrientation = .up
        if applyExifOrientation,
           let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
           let rawVal = props[kCGImagePropertyOrientation] as? UInt32,
           let parsed = CGImagePropertyOrientation(rawValue: rawVal) {
            orientation = parsed
        }
        return try extractRGB(from: cg, orientation: orientation)
    }

    /// Extract interleaved uint8 RGB pixels from any `CGImage`, optionally applying EXIF orientation.
    public static func extractRGB(
        from cgImage: CGImage,
        orientation: CGImagePropertyOrientation = .up
    ) throws -> (rgb: [UInt8], width: Int, height: Int) {
        let srcW = cgImage.width
        let srcH = cgImage.height
        guard srcW > 0 && srcH > 0 else {
            throw ImageError.invalidDimensions(width: srcW, height: srcH, byteCount: 0)
        }

        let swapAxes: Bool
        switch orientation {
        case .left, .leftMirrored, .right, .rightMirrored:
            swapAxes = true
        default:
            swapAxes = false
        }
        let outW = swapAxes ? srcH : srcW
        let outH = swapAxes ? srcW : srcH

        var rgba = [UInt8](repeating: 0, count: outW * outH * 4)
        guard let cs = CGColorSpace(name: CGColorSpace.sRGB),
              let ctx = CGContext(
                data: &rgba,
                width: outW,
                height: outH,
                bitsPerComponent: 8,
                bytesPerRow: outW * 4,
                space: cs,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
              )
        else {
            throw ImageError.cannotExtractRGB
        }

        if orientation != .up {
            let wf = CGFloat(srcW)
            let hf = CGFloat(srcH)
            let transform: CGAffineTransform
            switch orientation {
            case .up:
                transform = .identity
            case .upMirrored:
                transform = CGAffineTransform(a: -1, b: 0, c: 0, d: 1, tx: wf, ty: 0)
            case .down:
                transform = CGAffineTransform(a: -1, b: 0, c: 0, d: -1, tx: wf, ty: hf)
            case .downMirrored:
                transform = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: hf)
            case .leftMirrored:
                transform = CGAffineTransform(a: 0, b: -1, c: -1, d: 0, tx: hf, ty: wf)
            case .right:
                transform = CGAffineTransform(a: 0, b: -1, c: 1, d: 0, tx: 0, ty: wf)
            case .rightMirrored:
                transform = CGAffineTransform(a: 0, b: 1, c: 1, d: 0, tx: 0, ty: 0)
            case .left:
                transform = CGAffineTransform(a: 0, b: 1, c: -1, d: 0, tx: hf, ty: 0)
            }
            ctx.concatenate(transform)
            ctx.interpolationQuality = .none
        }

        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: srcW, height: srcH))
        var rgb = [UInt8](repeating: 0, count: outW * outH * 3)
        for i in 0..<(outW * outH) {
            rgb[i * 3] = rgba[i * 4]
            rgb[i * 3 + 1] = rgba[i * 4 + 1]
            rgb[i * 3 + 2] = rgba[i * 4 + 2]
        }
        return (rgb, outW, outH)
    }
}
