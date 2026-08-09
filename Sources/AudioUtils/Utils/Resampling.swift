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
/// Rates are scaled by 1024 before becoming integers, so rates that are not whole numbers
/// still resolve to 1/1024 Hz. The products stay far inside `Int64`: at 192 kHz the
/// numerator is under 2^28, leaving room for more output frames than an `Int32` index
/// could address anyway.
///
/// - Parameters:
///   - outputLength: Number of output frames.
///   - fromRate: Original sample rate.
///   - toRate: Target sample rate.
/// - Returns: `indices` as `int32`, `fractions` as `float32`.
func sourcePositions(
    outputLength: Int,
    fromRate: Float,
    toRate: Float
) -> (indices: MLXArray, fractions: MLXArray) {
    let scale = 1024.0
    let numerator = Int64((Double(fromRate) * scale).rounded())
    let denominator = Int64((Double(toRate) * scale).rounded())

    let outputIndices = MLXArray(0..<outputLength).asType(.int64)
    let scaledPositions = outputIndices * numerator
    let inputIndices = MLX.floorDivide(scaledPositions, denominator)
    let remainders = scaledPositions - inputIndices * denominator

    return (
        indices: inputIndices.asType(.int32),
        fractions: remainders.asType(.float32) / Float(denominator)
    )
}

// MARK: - Cubic Resampling

/// Vectorized cubic interpolation resampling using MLX operations
/// Achieves 84.3 dB SNR with 0.01% THD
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
    // The output length keeps its single-precision rule deliberately: it is what callers
    // and their tests are pinned to. Only the positions within it move to exact
    // arithmetic.
    let ratio = toRate / fromRate
    let inputLength = samples.shape[0]
    let outputLength = Int(Float(inputLength) * ratio)

    // Pre-compute all interpolation indices
    let (inputIndices, fractions) = sourcePositions(
        outputLength: outputLength, fromRate: fromRate, toRate: toRate
    )

    // Prepare sample arrays with padding for cubic interpolation
    let paddedSamples = MLX.padded(samples, widths: [IntOrPair((2, 2))])
    
    // Get the 4 points needed for cubic interpolation
    let idx0 = MLX.clip(inputIndices + 1, min: MLXArray(0), max: MLXArray(paddedSamples.shape[0] - 1))
    let idx1 = MLX.clip(inputIndices + 2, min: MLXArray(0), max: MLXArray(paddedSamples.shape[0] - 1))
    let idx2 = MLX.clip(inputIndices + 3, min: MLXArray(0), max: MLXArray(paddedSamples.shape[0] - 1))
    let idx3 = MLX.clip(inputIndices + 4, min: MLXArray(0), max: MLXArray(paddedSamples.shape[0] - 1))
    
    // Gather samples
    let y0 = MLX.takeAlong(paddedSamples, idx0, axis: 0)
    let y1 = MLX.takeAlong(paddedSamples, idx1, axis: 0)
    let y2 = MLX.takeAlong(paddedSamples, idx2, axis: 0)
    let y3 = MLX.takeAlong(paddedSamples, idx3, axis: 0)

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

/// High-quality resampling using AVAudioConverter
/// Provides professional-grade quality with hardware acceleration
/// Achieves 75.0 dB SNR with 0.02% THD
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
    // Convert MLXArray to Float array
    let inputArray = (0..<samples.shape[0]).map { i in
        samples[i].item(Float.self)
    }
    
    // Create audio formats
    guard let inputFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                          sampleRate: Double(fromRate),
                                          channels: 1,
                                          interleaved: false) else {
        throw ResamplingError.invalidFormat
    }

    guard let outputFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                           sampleRate: Double(toRate),
                                           channels: 1,
                                           interleaved: false) else {
        throw ResamplingError.invalidFormat
    }
    
    // Create converter
    guard let converter = AVAudioConverter(from: inputFormat, to: outputFormat) else {
        throw ResamplingError.conversionFailed
    }

    // Create input buffer
    guard let inputBuffer = AVAudioPCMBuffer(pcmFormat: inputFormat,
                                             frameCapacity: AVAudioFrameCount(inputArray.count)) else {
        throw ResamplingError.invalidFormat
    }
    inputBuffer.frameLength = AVAudioFrameCount(inputArray.count)
    
    // Copy input data
    if let channelData = inputBuffer.floatChannelData?[0] {
        for i in 0..<inputArray.count {
            channelData[i] = inputArray[i]
        }
    }
    
    // Calculate output size and create buffer
    let outputFrames = AVAudioFrameCount(Float(inputArray.count) * toRate / fromRate)
    guard let outputBuffer = AVAudioPCMBuffer(pcmFormat: outputFormat,
                                              frameCapacity: outputFrames) else {
        throw ResamplingError.invalidFormat
    }
    
    // Perform conversion
    var error: NSError?
    let status = converter.convert(to: outputBuffer, error: &error) { inNumPackets, outStatus in
        outStatus.pointee = .haveData
        return inputBuffer
    }
    
    guard status != .error, error == nil else {
        throw ResamplingError.conversionFailed
    }
    
    // Extract output data
    var output = [Float](repeating: 0, count: Int(outputBuffer.frameLength))
    if let channelData = outputBuffer.floatChannelData?[0] {
        for i in 0..<Int(outputBuffer.frameLength) {
            output[i] = channelData[i]
        }
    }
    
    // Convert back to MLXArray
    return MLXArray(output)
}

// MARK: - Linear Resampling

/// Simple linear interpolation resampling (fastest but lowest quality)
public func resampleLinear(
    _ samples: MLXArray,
    fromRate: Float,
    toRate: Float
) -> MLXArray {
    // Length rule unchanged, positions exact - see `resampleCubic`.
    let ratio = toRate / fromRate
    let inputLength = samples.shape[0]
    let outputLength = Int(Float(inputLength) * ratio)

    // Pre-compute indices and fractions
    let (inputIndices, fractions) = sourcePositions(
        outputLength: outputLength, fromRate: fromRate, toRate: toRate
    )

    // Clip indices to valid range
    let idx0 = MLX.clip(inputIndices, min: 0, max: inputLength - 2)
    let idx1 = MLX.clip(inputIndices + 1, min: 0, max: inputLength - 1)
    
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
    case high       // AVAudioConverter (professional quality, anti-aliasing)
}
