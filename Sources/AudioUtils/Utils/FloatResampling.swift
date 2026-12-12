//
//  FloatResampling.swift
//  AudioUtils
//
//  Resampling on [Float], without the MLXArray round trip.
//

import Foundation
import AVFoundation

/// Frames a resample produces: one for every output instant that falls inside the
/// input, which is `inputFrames * toRate / fromRate` rounded up.
///
/// Every resampler in this package sizes its output with this function, on `[Float]`
/// and on `MLXArray`, and so does ``AudioLoader``. It is the count
/// `scipy.signal.resample_poly`, `librosa.resample` and torchaudio's resampler
/// return. ``resampleTorchaudio(_:fromRate:toRate:lowpassFilterWidth:rolloff:method:)``
/// alone repeats its reference's own arithmetic, which is in single precision.
///
/// The arithmetic is in integers and exact at any length. Whole multiples of
/// `fromRate` are counted first, so the product of what is left with `toRate` stays
/// small.
public func expectedOutputFrames(inputFrames: Int, fromRate: Int, toRate: Int) -> Int {
    guard inputFrames > 0, fromRate > 0, toRate > 0 else { return 0 }
    let seconds = inputFrames / fromRate
    let rest = inputFrames % fromRate
    return seconds * toRate + (rest * toRate + fromRate - 1) / fromRate
}

/// ``expectedOutputFrames(inputFrames:fromRate:toRate:)`` for rates that need not be
/// whole numbers of hertz.
///
/// Whole rates are counted by that function, in integers. Any other rate is counted
/// as it was given, in `Double`. Taking it to a grid first, or through `Float`, moves
/// the count by a frame wherever the count stands on a whole number: 240,000 frames
/// at 48 kHz are 120,001 at 24,000.2 Hz, and 120,002 at the 24,000.2002 Hz that is
/// the nearest 1/1024 Hz.
///
/// A count that comes out a few units in the last place away from a whole number is
/// that number. A rate such as 24,000.2 Hz is not exact in binary, and what that adds
/// to the count is not an instant inside the input.
///
/// A rate that is not positive and finite gives no frames.
func expectedOutputFrames(inputFrames: Int, fromRate: Double, toRate: Double) -> Int {
    guard inputFrames > 0, fromRate > 0, toRate > 0, fromRate.isFinite, toRate.isFinite else { return 0 }
    let largestWhole = Double(Int32.max)
    if fromRate <= largestWhole, toRate <= largestWhole,
       let from = Int(exactly: fromRate), let to = Int(exactly: toRate) {
        return expectedOutputFrames(inputFrames: inputFrames, fromRate: from, toRate: to)
    }
    let exact = Double(inputFrames) * toRate / fromRate
    guard exact < 0x1p62 else { return 0 }
    let whole = exact.rounded()
    if abs(exact - whole) <= whole * 8 * Double.ulpOfOne {
        return max(1, Int(whole))
    }
    return Int(exact.rounded(.up))
}

/// Rates as whole numbers of 1/1024 Hz, for exact arithmetic on source positions at
/// rates that are not whole numbers of hertz.
///
/// At 192 kHz a scaled rate is under 2^28, so its product with a frame index stays
/// far inside `Int64`. A rate that is not positive, or too high for the scale, has
/// none.
func scaledRates(fromRate: Double, toRate: Double) -> (from: Int, to: Int)? {
    let scale = 1024.0
    let from = (fromRate * scale).rounded()
    let to = (toRate * scale).rounded()
    let largest = Double(Int32.max)
    guard from >= 1, to >= 1, from <= largest, to <= largest else { return nil }
    return (Int(from), Int(to))
}

// MARK: - Linear

/// Linear interpolation. Fastest, lowest quality, no anti-aliasing.
public func resampleLinear(
    _ samples: [Float],
    fromRate: Float,
    toRate: Float,
    outputLength: Int
) -> [Float] {
    // Double, not Float. `Float(i)` stops representing every integer past 2^24,
    // which is 5m49s of output at 48 kHz: beyond it consecutive output frames map to
    // the same source position, so the result duplicates some input frames and skips
    // others. The Float ratio drifts sooner than that - its ~6e-8 relative error puts
    // the source position half a frame out by ~3 minutes. Only the interpolation
    // fraction, which is in [0, 1), goes back to Float.
    let ratio = Double(toRate) / Double(fromRate)
    let inputLength = samples.count

    guard outputLength > 0 else { return [] }
    guard inputLength > 1 else {
        return [Float](repeating: samples.first ?? 0, count: outputLength)
    }

    var result = [Float](repeating: 0, count: outputLength)

    for i in 0..<outputLength {
        let inputPosition = Double(i) / ratio
        let index = min(max(Int(inputPosition), 0), inputLength - 1)
        let idx0 = index
        let idx1 = min(index + 1, inputLength - 1)
        // Once the sampling position reaches the last source frame there is no
        // right-hand neighbour to interpolate toward. Hold that endpoint instead of
        // clamping the index back by one while retaining the old fraction, which made
        // an upsampled signal jump backwards at its tail.
        let fraction: Float = idx0 == idx1 ? 0 : Float(inputPosition - Double(index))

        result[i] = samples[idx0] * (1 - fraction) + samples[idx1] * fraction
    }

    return result
}

// MARK: - Cubic

/// Catmull-Rom cubic interpolation.
///
/// Pure interpolation with no anti-aliasing stage, so downsampling folds content
/// above the new Nyquist back into the band. For anything feeding a model, prefer
/// ``resamplePolyphase(_:fromRate:toRate:design:)``.
public func resampleCubic(
    _ samples: [Float],
    fromRate: Float,
    toRate: Float,
    outputLength: Int
) -> [Float] {
    // Double for the same reason as `resampleLinear`.
    let ratio = Double(toRate) / Double(fromRate)
    let inputLength = samples.count

    guard outputLength > 0 else { return [] }
    guard inputLength >= 4 else {
        return resampleLinear(
            samples, fromRate: fromRate, toRate: toRate, outputLength: outputLength
        )
    }

    var result = [Float](repeating: 0, count: outputLength)

    // Catmull-Rom coefficients
    let c0: Float = -0.5
    let c1: Float = 1.5
    let c2: Float = 2.5
    let c3: Float = 2.0

    for i in 0..<outputLength {
        let inputPosition = Double(i) / ratio
        let index = Int(inputPosition)
        let f = Float(inputPosition - Double(index))

        let idx0 = max(0, min(index - 1, inputLength - 1))
        let idx1 = max(0, min(index, inputLength - 1))
        let idx2 = max(0, min(index + 1, inputLength - 1))
        let idx3 = max(0, min(index + 2, inputLength - 1))

        let y0 = samples[idx0]
        let y1 = samples[idx1]
        let y2 = samples[idx2]
        let y3 = samples[idx3]

        let a0 = c0 * y0 + c1 * y1 - c1 * y2 + (-c0) * y3
        let a1 = y0 - c2 * y1 + c3 * y2 - (-c0) * y3
        let a2 = c0 * y0 + (-c0) * y2
        let a3 = y1

        let f2 = f * f
        let f3 = f2 * f

        result[i] = a0 * f3 + a1 * f2 + a2 * f + a3
    }

    return result
}

// MARK: - AVAudioConverter

/// Apple's sample rate converter, with the algorithm and quality stated rather than
/// inherited.
///
/// Both are set explicitly on purpose. `AVAudioConverter`'s own defaults are Normal
/// at quality 64, which is neither of the settings a caller usually means: Mastering
/// at `.max` for a mastering-grade convert, Normal at `.medium` for a cheap one.
/// Leaving it implicit means asking for the former and silently getting the latter.
///
/// The converter is stateful and withholds its latency tail, so this pulls until it
/// drains rather than making a single `convert` call, and pads or trims to
/// `expectedLength` so the result is the length the caller sized for.
public func resampleAVAudioConverter(
    _ samples: [Float],
    fromRate: Float,
    toRate: Float,
    algorithm: String,
    quality: AVAudioQuality,
    expectedLength: Int
) throws -> [Float] {
    try resampleAVAudioConverter(
        samples,
        sourceRate: Double(fromRate),
        targetRate: Double(toRate),
        algorithm: algorithm,
        quality: quality,
        expectedLength: expectedLength
    )
}

/// ``resampleAVAudioConverter(_:fromRate:toRate:algorithm:quality:expectedLength:)``
/// at rates in `Double`, which is what the converter's formats and ``AudioLoader``
/// hold them in.
func resampleAVAudioConverter(
    _ samples: [Float],
    sourceRate: Double,
    targetRate: Double,
    algorithm: String,
    quality: AVAudioQuality,
    expectedLength: Int
) throws -> [Float] {
    guard let inputFormat = AVAudioFormat(
        commonFormat: .pcmFormatFloat32,
        sampleRate: sourceRate,
        channels: 1,
        interleaved: false
    ) else {
        throw ResamplingError.invalidFormat
    }

    guard let outputFormat = AVAudioFormat(
        commonFormat: .pcmFormatFloat32,
        sampleRate: targetRate,
        channels: 1,
        interleaved: false
    ) else {
        throw ResamplingError.invalidFormat
    }

    guard let converter = AVAudioConverter(from: inputFormat, to: outputFormat) else {
        throw ResamplingError.conversionFailed
    }

    converter.sampleRateConverterAlgorithm = algorithm
    converter.sampleRateConverterQuality = quality.rawValue

    guard let inputBuffer = AVAudioPCMBuffer(
        pcmFormat: inputFormat,
        frameCapacity: AVAudioFrameCount(max(1, samples.count))
    ) else {
        throw ResamplingError.invalidFormat
    }
    inputBuffer.frameLength = AVAudioFrameCount(samples.count)

    if let channelData = inputBuffer.floatChannelData?[0], !samples.isEmpty {
        samples.withUnsafeBufferPointer { pointer in
            channelData.update(from: pointer.baseAddress!, count: samples.count)
        }
    }

    /// Mutable state for the converter callback, which is `@Sendable`.
    final class InputProvider: @unchecked Sendable {
        var consumed = false
        let buffer: AVAudioPCMBuffer
        init(buffer: AVAudioPCMBuffer) { self.buffer = buffer }
    }
    let provider = InputProvider(buffer: inputBuffer)

    var output = [Float]()
    output.reserveCapacity(expectedLength)
    var reachedEnd = false
    var emptyPasses = 0

    while !reachedEnd && output.count < expectedLength {
        guard let outputBuffer = AVAudioPCMBuffer(
            pcmFormat: outputFormat,
            frameCapacity: AVAudioFrameCount(min(16_384, max(1, expectedLength - output.count)))
        ) else {
            throw ResamplingError.invalidFormat
        }

        var error: NSError?
        let status = converter.convert(to: outputBuffer, error: &error) { _, outStatus in
            if provider.consumed {
                outStatus.pointee = .endOfStream
                return nil
            }
            outStatus.pointee = .haveData
            provider.consumed = true
            return provider.buffer
        }

        guard status != .error, error == nil else {
            throw ResamplingError.conversionFailed
        }

        let produced = min(Int(outputBuffer.frameLength), expectedLength - output.count)
        if produced > 0, let channelData = outputBuffer.floatChannelData?[0] {
            output.append(contentsOf: UnsafeBufferPointer(start: channelData, count: produced))
            emptyPasses = 0
        } else {
            emptyPasses += 1
        }
        reachedEnd = status == .endOfStream
        if emptyPasses > 2 { break }
    }

    if output.count > expectedLength {
        output.removeLast(output.count - expectedLength)
    } else if output.count < expectedLength {
        output.append(contentsOf: [Float](repeating: 0, count: expectedLength - output.count))
    }
    return output
}
