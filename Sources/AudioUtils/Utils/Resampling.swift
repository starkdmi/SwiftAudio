//
//  Resampling.swift
//  AudioUtils
//
//  High-performance audio resampling algorithms
//

import MLX
import Foundation
import AVFoundation

// MARK: - Errors

public enum ResamplingError: Error {
    case invalidFormat
    case invalidParameters(String)
    case conversionFailed
}

// MARK: - Source Positions

/// The source position of each output frame, split into an exact integer index and a
/// fraction in [0, 1).
///
/// The obvious formulation - `MLXArray(0..<outputLength).asType(.float32) / ratio` - is
/// wrong for long inputs, in two compounding ways. `Float` represents every integer up
/// to 2^24 and then every second one, so past 2^24 output frames (5m49s at 48 kHz) the
/// index stops advancing one frame at a time: consecutive outputs land on the same
/// source frame, and rounding pushes others a frame too far, so the result duplicates
/// some input frames and skips others. The `Float` ratio drifts sooner still - its ~6e-8
/// relative error puts the position half a frame out at around three minutes.
///
/// So the position is computed as the exact rational `i * fromRate / toRate` in `Int64`
/// rather than by dividing floats: `floorDivide` gives the index and the remainder gives
/// the fraction, and neither ever loses a bit. Only the fraction, which is in [0, 1),
/// becomes `Float`.
///
/// The rates become integers through `scaledRates`, in units of 1/1024 Hz. For rates
/// that are whole numbers of hertz that is the ratio itself, and every position
/// inside the length `expectedOutputFrames` gives is inside the input. A rate between
/// two steps of that grid is taken to the nearer one, which at 24 kHz is two parts in
/// a hundred million of it. A position is then out by a few thousandths of a frame
/// after five seconds and by a few frames after an hour, and the last ones can fall
/// on or after the end of the input, where the interpolators hold the last sample.
///
/// - Parameters:
///   - outputLength: Number of output frames.
///   - fromRate: Original sample rate.
///   - toRate: Target sample rate.
/// - Returns: `indices` as `int32`, `fractions` as `float32`.
func sourcePositions(
    outputLength: Int,
    fromRate: Double,
    toRate: Double
) -> (indices: MLXArray, fractions: MLXArray) {
    guard let rates = scaledRates(fromRate: fromRate, toRate: toRate) else {
        return (indices: MLXArray([Int32]()), fractions: MLXArray([Float]()))
    }
    let numerator = Int64(rates.from)
    let denominator = Int64(rates.to)

    let outputIndices = MLXArray(0..<outputLength).asType(.int64)
    let scaledPositions = outputIndices * numerator
    let inputIndices = MLX.floorDivide(scaledPositions, denominator)
    let remainders = scaledPositions - inputIndices * denominator

    return (
        indices: inputIndices.asType(.int32),
        fractions: remainders.asType(.float32) / Float(denominator)
    )
}

/// Frames the interpolators on `MLXArray` return: `expectedOutputFrames` of the rates
/// as they were given, and none at rates `sourcePositions` has no positions for.
private func interpolatedLength(inputFrames: Int, sourceRate: Double, targetRate: Double) -> Int {
    guard scaledRates(fromRate: sourceRate, toRate: targetRate) != nil else { return 0 }
    return expectedOutputFrames(inputFrames: inputFrames, fromRate: sourceRate, toRate: targetRate)
}

// MARK: - Cubic Resampling

/// Vectorized cubic interpolation resampling using MLX operations
///
/// Catmull-Rom interpolation with no anti-aliasing stage, the same arithmetic as
/// ``resampleCubic(_:fromRate:toRate:outputLength:)`` on `[Float]` and the same
/// output: ``expectedOutputFrames(inputFrames:fromRate:toRate:)`` frames, with the
/// first and the last sample standing in for the neighbours an edge does not have.
///
/// - Parameters:
///   - samples: Input audio samples
///   - fromRate: Original sample rate
///   - toRate: Target sample rate
/// - Returns: Resampled audio
public func resampleCubic(
    _ samples: MLXArray,
    fromRate: Float,
    toRate: Float
) -> MLXArray {
    resampleCubic(samples, sourceRate: Double(fromRate), targetRate: Double(toRate))
}

/// ``resampleCubic(_:fromRate:toRate:)`` at rates in `Double`.
///
/// ``AudioLoader`` holds its rates in `Double`, and one that is not a whole number
/// of hertz does not come through `Float` as it went in. 24,000.4 Hz becomes
/// 24,000.4004 Hz, at which 240,000 frames at 48 kHz are 120,003 and not the
/// 120,002 they are.
func resampleCubic(
    _ samples: MLXArray,
    sourceRate: Double,
    targetRate: Double
) -> MLXArray {
    let inputLength = samples.shape[0]
    // Four points make a cubic. With fewer the `[Float]` function interpolates
    // linearly, and so does this one.
    guard inputLength >= 4 else {
        return resampleLinear(samples, sourceRate: sourceRate, targetRate: targetRate)
    }
    let outputLength = interpolatedLength(
        inputFrames: inputLength, sourceRate: sourceRate, targetRate: targetRate)
    guard outputLength > 0 else { return samples[0..<0] }

    // Pre-compute all interpolation indices
    let (inputIndices, fractions) = sourcePositions(
        outputLength: outputLength, fromRate: sourceRate, toRate: targetRate
    )

    // The four points around each position. Past either end the edge sample is
    // repeated. Zeros there would pull the first and the last output samples
    // towards zero.
    let last = inputLength - 1
    let idx0 = MLX.clip(inputIndices - 1, min: 0, max: last)
    let idx1 = MLX.clip(inputIndices, min: 0, max: last)
    let idx2 = MLX.clip(inputIndices + 1, min: 0, max: last)
    let idx3 = MLX.clip(inputIndices + 2, min: 0, max: last)

    // Gather samples
    let y0 = MLX.takeAlong(samples, idx0, axis: 0)
    let y1 = MLX.takeAlong(samples, idx1, axis: 0)
    let y2 = MLX.takeAlong(samples, idx2, axis: 0)
    let y3 = MLX.takeAlong(samples, idx3, axis: 0)

    // Catmull-Rom cubic interpolation coefficients
    let c0: Float = -0.5 // y0 and y3 weight in cubic term
    let c1: Float = 1.5  // y1 and y2 weight in cubic term
    let c2: Float = 2.5  // y1 weight in quadratic term
    let c3: Float = 2.0  // y2 weight in quadratic term

    let a0 = c0 * y0 + c1 * y1 - c1 * y2 + (-c0) * y3
    let a1 = y0 - c2 * y1 + c3 * y2 - (-c0) * y3
    let a2 = c0 * y0 + (-c0) * y2
    let a3 = y1

    // Polynomial evaluation
    let f = fractions
    let f2 = f * f
    let f3 = f2 * f

    let result = a0 * f3 + a1 * f2 + a2 * f + a3

    return result
}

// MARK: - AVAudioConverter Resampling

/// Sample rate conversion with Apple's converter, on its Mastering algorithm at the
/// highest quality.
///
/// The samples are read out of the array in one copy and go through
/// ``resampleAVAudioConverter(_:fromRate:toRate:algorithm:quality:expectedLength:)``.
/// That gives the converter its input once, tells it where the input ends and takes
/// everything the converter was holding back, so the end of the output is the end of
/// the input.
///
/// - Parameters:
///   - samples: Input audio samples
///   - fromRate: Original sample rate
///   - toRate: Target sample rate
/// - Returns: Resampled audio
public func resampleAVAudioConverter(
    _ samples: MLXArray,
    fromRate: Float,
    toRate: Float
) throws -> MLXArray {
    let input = samples.asArray(Float.self)
    let output = try resampleAVAudioConverter(
        input,
        fromRate: fromRate,
        toRate: toRate,
        algorithm: AVSampleRateConverterAlgorithm_Mastering,
        quality: .max,
        expectedLength: expectedOutputFrames(
            inputFrames: input.count, fromRate: Double(fromRate), toRate: Double(toRate))
    )
    return MLXArray(output)
}

// MARK: - Linear Resampling

/// Simple linear interpolation resampling (fastest but lowest quality)
///
/// The same arithmetic as ``resampleLinear(_:fromRate:toRate:outputLength:)`` on
/// `[Float]` and the same output: ``expectedOutputFrames(inputFrames:fromRate:toRate:)``
/// frames, the last sample held for the positions after it.
public func resampleLinear(
    _ samples: MLXArray,
    fromRate: Float,
    toRate: Float
) -> MLXArray {
    resampleLinear(samples, sourceRate: Double(fromRate), targetRate: Double(toRate))
}

/// ``resampleLinear(_:fromRate:toRate:)`` at rates in `Double`, for the reason
/// `resampleCubic(_:sourceRate:targetRate:)` gives.
func resampleLinear(
    _ samples: MLXArray,
    sourceRate: Double,
    targetRate: Double
) -> MLXArray {
    let inputLength = samples.shape[0]
    let outputLength = interpolatedLength(
        inputFrames: inputLength, sourceRate: sourceRate, targetRate: targetRate)
    guard outputLength > 0 else { return samples[0..<0] }

    // Pre-compute indices and fractions
    let (inputIndices, fractions) = sourcePositions(
        outputLength: outputLength, fromRate: sourceRate, toRate: targetRate
    )

    // A position on or after the last sample has no neighbour to its right, and both
    // indices land on that sample. Stepping the left one back instead, with the
    // fraction kept, made the end of an upsampled signal jump backwards.
    let last = inputLength - 1
    let idx0 = MLX.clip(inputIndices, min: 0, max: last)
    let idx1 = MLX.clip(inputIndices + 1, min: 0, max: last)

    // Gather samples and interpolate
    let y0 = MLX.takeAlong(samples, idx0, axis: 0)
    let y1 = MLX.takeAlong(samples, idx1, axis: 0)

    return y0 * (1 - fractions) + y1 * fractions
}

// MARK: - Polyphase Resampling

/// Polyphase resampling for rational rate changes.
///
/// - Important: Reimplemented in 1.2.0 on the band-limited sinc engine in
///   `PolyphaseResampling.swift`, and the output is not what it was. The previous
///   implementation materialised the zero-stuffed signal - `samples.count * L`
///   elements, which is 70 M for a 10 s prompt at 22.05 kHz -> 16 kHz, where
///   `L = 320` - and filtered it with a Hamming window at 90% of Nyquist, a design
///   that was authored here rather than quoted from anywhere. It had no callers in
///   any repository, so nothing was reproducing its numbers.
///
///   `filterSize` is accepted for source compatibility and ignored: the replacement
///   is specified by a ``ResamplerDesign``, whose length follows from Kaiser's
///   formulas rather than from a tap count. Pass a design to
///   ``resamplePolyphase(_:fromRate:toRate:design:)`` instead.
@available(*, deprecated, message: "Use resamplePolyphase(_:fromRate:toRate:design:). filterSize is ignored.")
public func resamplePolyphase(
    _ samples: MLXArray,
    upsample: Int,
    downsample: Int,
    filterSize: Int = 64
) throws -> MLXArray {
    guard upsample > 0 && downsample > 0 else {
        throw ResamplingError.invalidParameters("Upsample and downsample factors must be positive")
    }

    let divisor = greatestCommonDivisor(upsample, downsample)
    let up = upsample / divisor
    let down = downsample / divisor
    if up == 1 && down == 1 {
        return samples
    }

    let input = samples.asArray(Float.self)
    if input.isEmpty { return samples }
    return MLXArray(resamplePolyphase(input, up: up, down: down, design: .kaiserBest))
}

// MARK: - Quality Modes

/// Resample with automatic quality selection
public func resample(
    _ samples: MLXArray,
    fromRate: Float,
    toRate: Float,
    quality: ResamplingQuality = .balanced
) throws -> MLXArray {
    switch quality {
    case .fast:
        return resampleLinear(samples, fromRate: fromRate, toRate: toRate)
    case .balanced:
        return resampleCubic(samples, fromRate: fromRate, toRate: toRate)
    case .high:
        return try resampleAVAudioConverter(samples, fromRate: fromRate, toRate: toRate)
    }
}

public enum ResamplingQuality {
    case fast       // Linear interpolation (lowest quality, fastest)
    case balanced   // Cubic interpolation (excellent quality, 84.3 dB SNR)
    case high       // AVAudioConverter, Mastering algorithm at the highest quality
}
