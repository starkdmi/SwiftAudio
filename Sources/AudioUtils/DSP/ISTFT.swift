//
//  ISTFT.swift
//  AudioUtils
//
//  High-performance Inverse Short-Time Fourier Transform
//

import Foundation
import MLX
import MLXFast
import MLXNN

// MARK: - Constants

/// Numerical stability epsilon for normalization
private let numericalStabilityEpsilon: Float = 1e-8

// MARK: - Overlap normalization

/// The squared window added up over `numFrames` frames, one every `hopLength` samples.
private func overlapSum(windowSquared: MLXArray, numFrames: Int, hopLength: Int) -> MLXArray {
    let frameLength = windowSquared.shape[0]
    let buffer = MLXArray.zeros([(numFrames - 1) * hopLength + frameLength], dtype: .float32)
    let positions = MLXArray(0..<numFrames).expandedDimensions(axis: 1) * hopLength +
                    MLXArray(0..<frameLength).expandedDimensions(axis: 0)
    return buffer.at[positions.flattened()].add(tiled(windowSquared, repetitions: [numFrames]))
}

/// What overlap-added frames are divided by: at each sample, the squared window
/// summed over the frames that cover it.
///
/// The sum is the same from one hop to the next wherever every frame that can cover
/// a sample is there, which is everywhere but the first and the last stretch of a
/// frame's length. So it is added up over the first few frames only, and the hop
/// that repeats is repeated between their start and their end. That costs the same
/// at any length and is done on every call.
///
/// Nothing is kept between calls. A buffer used to be, one for every number of
/// frames a process had seen, as long as the signal each: it grew with every new
/// length. It was kept under the frame count, the hop and the frame length without
/// the window, so a second window of the same size was divided by the first one's
/// sum.
///
/// - Parameters:
///   - windowSquared: The window squared, one frame long.
///   - numFrames: Frames in the signal, at least one.
///   - hopLength: Samples from one frame to the next.
/// - Returns: `(numFrames - 1) * hopLength` samples and one frame more.
func overlapNormalization(windowSquared: MLXArray, numFrames: Int, hopLength: Int) -> MLXArray {
    let frameLength = windowSquared.shape[0]
    // Frames over one sample, once all of them are there.
    let overlapping = (frameLength + hopLength - 1) / hopLength
    // One frame more than that holds a start, a hop of the repeating part and an end.
    guard numFrames > overlapping + 1 else {
        return overlapSum(windowSquared: windowSquared, numFrames: numFrames, hopLength: hopLength)
    }
    let first = overlapSum(windowSquared: windowSquared, numFrames: overlapping + 1, hopLength: hopLength)
    let start = (overlapping - 1) * hopLength
    let hop = first[start..<(start + hopLength)]

    var parts: [MLXArray] = []
    if start > 0 { parts.append(first[0..<start]) }
    parts.append(tiled(hop, repetitions: [numFrames - overlapping + 1]))
    // With a hop longer than a frame there is no end to add: the last hop is cut.
    if frameLength > hopLength { parts.append(first[((overlapping + 1) * hopLength)...]) }

    let length = (numFrames - 1) * hopLength + frameLength
    return MLX.concatenated(parts, axis: 0)[0..<length]
}

// MARK: - MLX-Optimized iSTFT Implementation

/// MLX-optimized iSTFT using scatter-add operations like Python
public func istft(
    real: MLXArray,
    imag: MLXArray,
    nFFT: Int = 2048,
    hopLength: Int = 512,
    winLength: Int? = nil,
    window: MLXArray? = nil,
    center: Bool = true,
    length: Int? = nil
) -> MLXArray {
    let actualWinLength = winLength ?? nFFT
    // A single window may have leading singleton axes for broadcasting over
    // batches and frames. Normalization needs its length along the sample axis.
    let actualWindow = window?.flattened() ?? createHannWindow(actualWinLength, periodic: true)

    // Get windowed time-domain frames
    let stftComplex = real + MLXArray(real: 0, imaginary: 1) * imag
    let timeFrames = MLX.irfft(stftComplex.transposed(0, 2, 1), n: nFFT, axis: -1)
    let windowedFrames = timeFrames * actualWindow
    
    let batchSize = windowedFrames.shape[0]
    let numFrames = windowedFrames.shape[1]
    let frameLength = windowedFrames.shape[2]
    let olaLen = (numFrames - 1) * hopLength + frameLength
    
    // What the overlap-added frames are divided by, from this call's window
    let normBuffer = MLX.maximum(
        overlapNormalization(
            windowSquared: actualWindow * actualWindow, numFrames: numFrames, hopLength: hopLength),
        MLXArray(numericalStabilityEpsilon))

    // Optimized overlap-add using MLX scatter operations
    var output = MLXArray.zeros([batchSize, olaLen], dtype: .float32)
    
    // Reshape for vectorized scatter
    let windowedFlat = windowedFrames.reshaped([batchSize, -1])
    
    // Pre-compute positions
    let positions = MLXArray(0..<numFrames).expandedDimensions(axis: 1) * hopLength +
                   MLXArray(0..<frameLength).expandedDimensions(axis: 0)
    let positionsFlat = positions.flattened()
    
    // Optimized scatter-add with minimal overhead
    if batchSize == 1 {
        // Single batch - direct scatter-add without loop
        output[0] = output[0].at[positionsFlat].add(windowedFlat[0])
    } else {
        // Multiple batches - use simple loop
        for b in 0..<batchSize {
            output[b] = output[b].at[positionsFlat].add(windowedFlat[b])
        }
    }
    
    // Apply normalization
    output = output / normBuffer.expandedDimensions(axis: 0)
    
    // Apply center trimming
    if center {
        let startCut = nFFT / 2
        output = output[0..., startCut...]
    }
    
    // Apply length adjustment
    if let audioLength = length {
        let currentLen = output.shape[1]
        if currentLen > audioLength {
            output = output[0..., 0..<audioLength]
        } else if currentLen < audioLength {
            // Pad with zeros - this is the correct approach
            let padAmount = audioLength - currentLen
            let padding = MLXArray.zeros([output.shape[0], padAmount], dtype: output.dtype)
            output = MLX.concatenated([output, padding], axis: 1)
        }
    }
    
    return output
}


// MARK: - Batch Processing with Module

/// ISTFT Module for efficient batch processing
public class ISTFTModule: Module {
    let nFFT: Int
    let hopLength: Int
    let winLength: Int
    let center: Bool
    let windowFunc: MLXArray
    
    public init(nFFT: Int = 2048, hopLength: Int? = nil, winLength: Int? = nil,
                window: String = "hann", center: Bool = true) {
        self.nFFT = nFFT
        self.hopLength = hopLength ?? nFFT / 4
        self.winLength = winLength ?? nFFT
        self.center = center
        
        // Create window
        switch window {
        case "hann", "hann_window":
            self.windowFunc = createHannWindow(self.winLength)
        case "hamming":
            self.windowFunc = createHammingWindow(self.winLength)
        case "blackman":
            self.windowFunc = createBlackmanWindow(self.winLength)
        default:
            self.windowFunc = createHannWindow(self.winLength)
        }
        
        super.init()
    }
    
    /// Process STFT data through inverse transform
    /// - Parameters:
    ///   - real: Real part [batch, channels, freq, time]
    ///   - imag: Imaginary part [batch, channels, freq, time]
    /// - Returns: Reconstructed signal [batch, channels, time]
    public func callAsFunction(real: MLXArray, imag: MLXArray) -> MLXArray {
        let shape = real.shape
        let batchSize = shape[0]
        let channels = shape[1]
        let freqBins = shape[2]
        let timeFrames = shape[3]

        // Reshape to process all channels at once
        let combinedBatch = batchSize * channels

        // Reshape to [batch*channels, freq, time]
        let realFlat = real.reshaped([combinedBatch, freqBins, timeFrames])
        let imagFlat = imag.reshaped([combinedBatch, freqBins, timeFrames])

        // Apply ISTFT
        let outputFlat = istft(real: realFlat, imag: imagFlat, nFFT: nFFT,
                              hopLength: hopLength, winLength: winLength,
                              window: windowFunc, center: center)

        // Reshape back to [batch, channels, time]
        let outputLength = outputFlat.shape[1]
        let output = outputFlat.reshaped([batchSize, channels, outputLength])

        return output
    }
}

// MARK: - Convenience Functions

/// Reconstruct signal from magnitude and phase
public func reconstructFromMagPhase(
    magnitude: MLXArray,
    phase: MLXArray,
    nFFT: Int = 2048,
    hopLength: Int = 512,
    winLength: Int? = nil,
    window: MLXArray? = nil,
    center: Bool = true,
    length: Int? = nil
) -> MLXArray {
    // Convert magnitude and phase to real and imaginary
    let real = magnitude * MLX.cos(phase)
    let imag = magnitude * MLX.sin(phase)

    return istft(
        real: real,
        imag: imag,
        nFFT: nFFT,
        hopLength: hopLength,
        winLength: winLength,
        window: window,
        center: center,
        length: length
    )
}
