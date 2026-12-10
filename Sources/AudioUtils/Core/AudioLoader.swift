//
//  AudioLoader.swift
//  AudioUtils
//
//  High-performance audio loading with comprehensive validation
//

import Foundation
import AVFoundation
import MLX
import Accelerate

// MARK: - Audio Loader

/// High-performance audio loader with comprehensive format support and validation
public class AudioLoader {
    
    // MARK: - Configuration
    
    public struct Configuration {
        public let targetSampleRate: Double
        public let maxFileSize: Int
        public let maxDuration: Double
        public let enableFloat16: Bool
        public let normalizationMode: NormalizationMode
        public let resamplingMethod: ResamplingMethod
        
        public enum NormalizationMode {
            case automatic
            case manual(scale: Float)
            case none
        }
        
        public enum ResamplingMethod {
            case none                     // No resample (targetSampleRate ignored)
            case avAudioConverter(       // AVAudioConverter with the given settings
                algorithm: String,
                quality: AVAudioQuality
            )
            /// Catmull-Rom interpolation. It has no filter: going down it folds
            /// everything above the new Nyquist frequency back into the band at full
            /// level, and going up it rolls off the top of the band and leaves images
            /// above it.
            case cubic
            case linear                   // Fastest, lower quality
            /// The default: a band-limited sinc in both directions,
            /// ``resamplePolyphase(_:fromRate:toRate:design:)`` with
            /// ``ResamplerDesign/kaiserBest``.
            ///
            /// Content above the lower of the two Nyquist frequencies is removed,
            /// whichever way the rate moves, and what is below 0.85 of it passes
            /// unchanged. Computed on the CPU in `Double`, so the result does not depend
            /// on the OS release. For a rate that is not a whole number, which has no
            /// rational ratio to build the filter for, this is `AVAudioConverter` with
            /// the Mastering algorithm at maximum quality.
            case auto
        }
        
        public init(
            targetSampleRate: Double = 48000.0,
            maxFileSize: Int = 500 * 1024 * 1024, // 500MB
            maxDuration: Double = 300.0, // 5 minutes
            enableFloat16: Bool = false,
            normalizationMode: NormalizationMode = .automatic,
            resamplingMethod: ResamplingMethod = .auto
        ) {
            self.targetSampleRate = targetSampleRate
            self.maxFileSize = maxFileSize
            self.maxDuration = maxDuration
            self.enableFloat16 = enableFloat16
            self.normalizationMode = normalizationMode
            self.resamplingMethod = resamplingMethod
        }
    }
    
    // MARK: - Constants
    
    /// Supported audio formats
    public static let supportedExtensions: Set<String> = [
        "wav", "mp3", "m4a", "aac", "flac", "aiff", "aif", "mp4", "caf"
    ]
    
    /// Supported sample rates
    public static let supportedSampleRates: Set<Double> = [
        8000, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 192000
    ]
    
    // MARK: - Properties
    
    private let config: Configuration
    
    // MARK: - Initialization
    
    public init(config: Configuration = Configuration()) {
        self.config = config
    }
    
    // MARK: - Public Methods
    
    /// Load audio from file URL.
    ///
    /// The result has one channel. A stereo file is mixed down: each frame is the
    /// mean of its two channels.
    public func load(from url: URL) throws -> MLXArray {
        // Validate file exists
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw AudioLoaderError.fileNotFound(url.path)
        }
        
        // Validate file extension
        let fileExtension = url.pathExtension.lowercased()
        guard Self.supportedExtensions.contains(fileExtension) else {
            throw AudioLoaderError.unsupportedFormat(fileExtension)
        }
        
        // Validate file size
        let attributes = try FileManager.default.attributesOfItem(atPath: url.path)
        if let fileSize = attributes[.size] as? Int, fileSize > config.maxFileSize {
            throw AudioLoaderError.fileTooLarge(size: fileSize, maxSize: config.maxFileSize)
        }
        
        // Open audio file
        let audioFile = try AVAudioFile(forReading: url)
        
        // Validate format
        let format = audioFile.fileFormat
        guard format.channelCount > 0 && format.channelCount <= 2 else {
            throw AudioLoaderError.invalidChannelCount(Int(format.channelCount))
        }
        
        // Validate duration
        let duration = Double(audioFile.length) / format.sampleRate
        guard duration <= config.maxDuration else {
            throw AudioLoaderError.audioTooLong(duration: duration, maxDuration: config.maxDuration)
        }
        
        // Read samples
        let samples = try readSamples(from: audioFile)
        
        // Validate samples
        guard !samples.isEmpty else {
            throw AudioLoaderError.emptySamples
        }
        
        if samples.contains(where: { $0.isNaN || $0.isInfinite }) {
            throw AudioLoaderError.invalidSampleValues
        }
        
        // Resample if needed
        let resampled = try resampleIfNeeded(
            samples: samples,
            fromRate: format.sampleRate,
            toRate: config.targetSampleRate
        )
        
        // Normalize
        let normalized = normalize(resampled)
        
        // Convert to MLX
        var audioArray = MLXArray(normalized)
        
        // Convert to Float16 if enabled
        if config.enableFloat16 {
            audioArray = audioArray.asType(.float16)
        }
        
        return audioArray
    }
    
    /// Load audio from file path
    public func load(from path: String) throws -> MLXArray {
        return try load(from: URL(fileURLWithPath: path))
    }
    
    /// Load mono audio.
    ///
    /// The same as `load(from:)`, which already returns one channel whatever the file
    /// holds; this remains for call sites that name what they expect.
    public func loadMono(from url: URL) throws -> MLXArray {
        try load(from: url)
    }
    
    // MARK: - AudioData Support
    
    /// Load audio as AudioData (Float array with metadata).
    ///
    /// The result has one channel. A stereo file is mixed down: each frame is the
    /// mean of its two channels.
    public func loadBuffer(from url: URL) throws -> AudioData {
        // Validate file exists
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw AudioLoaderError.fileNotFound(url.path)
        }
        
        // Validate file extension
        let fileExtension = url.pathExtension.lowercased()
        guard Self.supportedExtensions.contains(fileExtension) else {
            throw AudioLoaderError.unsupportedFormat(fileExtension)
        }
        
        // Validate file size
        let attributes = try FileManager.default.attributesOfItem(atPath: url.path)
        if let fileSize = attributes[.size] as? Int, fileSize > config.maxFileSize {
            throw AudioLoaderError.fileTooLarge(size: fileSize, maxSize: config.maxFileSize)
        }
        
        // Open audio file
        let audioFile = try AVAudioFile(forReading: url)
        
        // Validate format
        let format = audioFile.fileFormat
        guard format.channelCount > 0 && format.channelCount <= 2 else {
            throw AudioLoaderError.invalidChannelCount(Int(format.channelCount))
        }
        
        // Validate duration
        let duration = Double(audioFile.length) / format.sampleRate
        guard duration <= config.maxDuration else {
            throw AudioLoaderError.audioTooLong(duration: duration, maxDuration: config.maxDuration)
        }
        
        // Read samples
        let samples = try readSamples(from: audioFile)
        
        // Validate samples
        guard !samples.isEmpty else {
            throw AudioLoaderError.emptySamples
        }
        
        if samples.contains(where: { $0.isNaN || $0.isInfinite }) {
            throw AudioLoaderError.invalidSampleValues
        }
        
        // Resample if needed
        let resampled = try resampleIfNeeded(
            samples: samples,
            fromRate: format.sampleRate,
            toRate: config.targetSampleRate
        )
        
        // Normalize
        let normalized = normalize(resampled)
        
        // Determine final sample rate
        let useOriginalRate: Bool
        switch config.resamplingMethod {
        case .none:
            useOriginalRate = true
        default:
            useOriginalRate = false
        }
        let finalSampleRate = useOriginalRate ? format.sampleRate : config.targetSampleRate
        
        return AudioData(
            samples: normalized,
            sampleRate: Int(finalSampleRate),
            duration: Double(normalized.count) / finalSampleRate
        )
    }
    
    /// Load audio as AudioData from file path
    public func loadBuffer(from path: String) throws -> AudioData {
        return try loadBuffer(from: URL(fileURLWithPath: path))
    }
    
    /// Load mono audio as AudioData.
    ///
    /// The same as `loadBuffer(from:)`, which already returns one channel
    /// whatever the file holds; this remains for call sites that name what they expect.
    public func loadMonoBuffer(from url: URL) throws -> AudioData {
        try loadBuffer(from: url)
    }
    
    /// Get audio file information without loading the full audio
    public func getAudioInfo(from url: URL) throws -> (sampleRate: Double, duration: Double, channels: Int) {
        // Validate file exists
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw AudioLoaderError.fileNotFound(url.path)
        }
        
        // Open audio file
        let audioFile = try AVAudioFile(forReading: url)
        let format = audioFile.fileFormat
        
        return (
            sampleRate: format.sampleRate,
            duration: Double(audioFile.length) / format.sampleRate,
            channels: Int(format.channelCount)
        )
    }
    
    /// Get audio file information from path
    public func getAudioInfo(from path: String) throws -> (sampleRate: Double, duration: Double, channels: Int) {
        return try getAudioInfo(from: URL(fileURLWithPath: path))
    }
    
    // MARK: - Private Methods
    
    /// Every frame of the file as one channel: a mono file's samples as they are, and
    /// for a file with more channels the mean of each frame's channels.
    private func readSamples(from audioFile: AVAudioFile) throws -> [Float] {
        let frameCount = Int(audioFile.length)
        let channelCount = Int(audioFile.processingFormat.channelCount)
        
        guard let buffer = AVAudioPCMBuffer(
            pcmFormat: audioFile.processingFormat,
            frameCapacity: AVAudioFrameCount(frameCount)
        ) else {
            throw AudioLoaderError.bufferCreationFailed
        }
        
        // `read(into:)` is not guaranteed to fill the buffer in a single call — it stops
        // on internal block boundaries, so one read can return fewer frames than the file
        // holds. Keep reading until the file is exhausted.
        var samples = [Float]()
        samples.reserveCapacity(frameCount)

        while samples.count < frameCount {
            buffer.frameLength = 0
            try audioFile.read(into: buffer)

            let framesRead = Int(buffer.frameLength)
            guard framesRead > 0 else { break }

            guard let floatChannelData = buffer.floatChannelData else {
                throw AudioLoaderError.channelDataAccessFailed
            }

            let firstFrame = samples.count
            samples.append(contentsOf: UnsafeBufferPointer(start: floatChannelData[0], count: framesRead))

            // The other channels are added and the sum divided by their number.
            // Keeping only the first would drop whatever is panned away from it.
            if channelCount > 1 {
                samples.withUnsafeMutableBufferPointer { mixed in
                    let mix = mixed.baseAddress! + firstFrame
                    for channel in 1..<channelCount {
                        vDSP_vadd(mix, 1, floatChannelData[channel], 1, mix, 1, vDSP_Length(framesRead))
                    }
                    var scale = 1 / Float(channelCount)
                    vDSP_vsmul(mix, 1, &scale, mix, 1, vDSP_Length(framesRead))
                }
            }
        }

        return samples
    }
    
    private func resampleIfNeeded(samples: [Float], fromRate: Double, toRate: Double) throws -> [Float] {
        switch config.resamplingMethod {
        case .none:
            return samples
            
        case .avAudioConverter(let algorithm, let quality):
            guard fromRate != toRate else { return samples }
            return try resampleWithAVAudioConverter(
                samples: samples,
                fromRate: fromRate,
                toRate: toRate,
                algorithm: algorithm,
                quality: quality
            )
            
        case .cubic:
            guard fromRate != toRate else { return samples }
            let mlxSamples = MLXArray(samples)
            let resampled = resampleCubic(mlxSamples, fromRate: Float(fromRate), toRate: Float(toRate))
            return resampled.asArray(Float.self)
            
        case .linear:
            guard fromRate != toRate else { return samples }
            let mlxSamples = MLXArray(samples)
            let resampled = resampleLinear(mlxSamples, fromRate: Float(fromRate), toRate: Float(toRate))
            return resampled.asArray(Float.self)
            
        case .auto:
            guard fromRate != toRate else { return samples }
            // A band-limited sinc in both directions. Rates that are whole numbers
            // have a rational ratio, which is what the polyphase filter is built for.
            if let from = Int(exactly: fromRate), let to = Int(exactly: toRate) {
                return resamplePolyphase(samples, fromRate: from, toRate: to)
            }
            return try resampleWithAVAudioConverter(
                samples: samples,
                fromRate: fromRate,
                toRate: toRate,
                algorithm: AVSampleRateConverterAlgorithm_Mastering,
                quality: .max
            )
        }
    }
    
    /// Sample rate conversion through `AVAudioConverter`.
    ///
    /// The converter's filter looks ahead, so at the end of its input it asks for
    /// more. It has to be told there is none: handed the same buffer again, it reads
    /// the start of the file as what follows the end, and the first few milliseconds
    /// of the file leak into the last ones. `resampleAVAudioConverter` supplies the
    /// samples once, signals the end of the stream and pulls until the converter has
    /// given up everything it was holding.
    private func resampleWithAVAudioConverter(
        samples: [Float],
        fromRate: Double,
        toRate: Double,
        algorithm: String,
        quality: AVAudioQuality
    ) throws -> [Float] {
        // Round up, as this always has: one frame for every output instant inside the
        // file. The converter yields the nearest whole number of frames, so when that
        // is one fewer, the last frame is silence.
        let outputFrameCount = Int(ceil(Double(samples.count) * toRate / fromRate))
        do {
            return try resampleAVAudioConverter(
                samples,
                fromRate: Float(fromRate),
                toRate: Float(toRate),
                algorithm: algorithm,
                quality: quality,
                expectedLength: outputFrameCount
            )
        } catch ResamplingError.invalidFormat {
            throw AudioLoaderError.formatCreationFailed
        } catch {
            throw AudioLoaderError.resamplingFailed(
                "sample rate conversion from \(fromRate) Hz to \(toRate) Hz failed"
            )
        }
    }
    
    private func normalize(_ samples: [Float]) -> [Float] {
        switch config.normalizationMode {
        case .automatic:
            // Use vDSP for better performance (2.36x faster than MLX)
            var result = samples
            
            // Find max absolute value
            var maxValue: Float = 0
            vDSP_maxmgv(samples, 1, &maxValue, vDSP_Length(samples.count))
            
            // Avoid division by zero
            var scale = maxValue > 1e-10 ? 1.0 / maxValue : 1.0
            
            // Scale samples
            vDSP_vsmul(samples, 1, &scale, &result, 1, vDSP_Length(samples.count))
            
            return result
            
        case .manual(let scale):
            return samples.map { $0 * scale }
            
        case .none:
            return samples
        }
    }
}

// MARK: - Errors

public enum AudioLoaderError: LocalizedError {
    case fileNotFound(String)
    case unsupportedFormat(String)
    case fileTooLarge(size: Int, maxSize: Int)
    case audioTooLong(duration: Double, maxDuration: Double)
    case invalidChannelCount(Int)
    case emptySamples
    case invalidSampleValues
    case bufferCreationFailed
    case channelDataAccessFailed
    case formatCreationFailed
    case converterCreationFailed
    case resamplingFailed(String)
    
    public var errorDescription: String? {
        switch self {
        case .fileNotFound(let path):
            return "Audio file not found: \(path)"
        case .unsupportedFormat(let ext):
            return "Unsupported format: .\(ext)"
        case .fileTooLarge(let size, let maxSize):
            return "File too large: \(size / 1_048_576)MB > \(maxSize / 1_048_576)MB"
        case .audioTooLong(let duration, let maxDuration):
            return "Audio too long: \(String(format: "%.1f", duration))s > \(String(format: "%.1f", maxDuration))s"
        case .invalidChannelCount(let count):
            return "Invalid channels: \(count)"
        case .emptySamples:
            return "No audio samples found"
        case .invalidSampleValues:
            return "Audio contains NaN or Inf values"
        case .bufferCreationFailed:
            return "Failed to create audio buffer"
        case .channelDataAccessFailed:
            return "Failed to access channel data"
        case .formatCreationFailed:
            return "Failed to create audio format"
        case .converterCreationFailed:
            return "Failed to create audio converter"
        case .resamplingFailed(let reason):
            return "Resampling failed: \(reason)"
        }
    }
}
