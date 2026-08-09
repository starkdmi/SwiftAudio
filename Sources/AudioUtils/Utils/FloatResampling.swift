//
//  FloatResampling.swift
//  AudioUtils
//
//  Resampling on [Float], without the MLXArray round trip.
//

import Foundation
import AVFoundation

/// Frames a resample is expected to produce.
///
/// Rounded, and computed in `Double`: `Int(Float(n) * ratio)` truncates, and at
/// 48 kHz for a few minutes of audio the `Float` ratio is not precise enough to land
/// on the right frame.
public func expectedOutputFrames(inputFrames: Int, fromRate: Int, toRate: Int) -> Int {
    Int((Double(inputFrames) * Double(toRate) / Double(fromRate)).rounded())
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
    guard let inputFormat = AVAudioFormat(
        commonFormat: .pcmFormatFloat32,
        sampleRate: Double(fromRate),
        channels: 1,
        interleaved: false
    ) else {
        throw ResamplingError.invalidFormat
    }

    guard let outputFormat = AVAudioFormat(
        commonFormat: .pcmFormatFloat32,
        sampleRate: Double(toRate),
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
