//
//  AudioLoaderTests.swift
//  AudioUtilsTests
//
//  What the loader returns for a file whose contents are known.
//

import XCTest
import AVFoundation
@testable import AudioUtils

/// ``AudioLoader`` against files written here, so every expected sample is known.
///
/// The files are 32-bit float WAV, which stores a `Float` exactly, and the loader is
/// asked for `loadBuffer(from:)` rather than `load(from:)`, so nothing below evaluates
/// an MLX array: these run on `[Float]`, AVFoundation and Accelerate only and need no
/// Metal library.
final class AudioLoaderTests: XCTestCase {

    // MARK: - Files

    private var directory: URL!

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("AudioLoaderTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try FileManager.default.removeItem(at: directory)
    }

    /// Writes one `[Float]` per channel as a 32-bit float WAV and returns its URL.
    private func writeWAV(_ channels: [[Float]], sampleRate: Int) throws -> URL {
        let frames = channels[0].count
        let url = directory.appendingPathComponent("\(UUID().uuidString).wav")
        let format = try XCTUnwrap(AVAudioFormat(
            commonFormat: .pcmFormatFloat32, sampleRate: Double(sampleRate),
            channels: AVAudioChannelCount(channels.count), interleaved: false))
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(
            pcmFormat: format, frameCapacity: AVAudioFrameCount(frames)))
        buffer.frameLength = AVAudioFrameCount(frames)
        let destination = try XCTUnwrap(buffer.floatChannelData)
        for (index, channel) in channels.enumerated() {
            XCTAssertEqual(channel.count, frames)
            channel.withUnsafeBufferPointer {
                destination[index].update(from: $0.baseAddress!, count: frames)
            }
        }
        // The file is closed, and its header completed, when it is released.
        try autoreleasepool {
            let file = try AVAudioFile(
                forWriting: url, settings: format.settings,
                commonFormat: .pcmFormatFloat32, interleaved: false)
            try file.write(from: buffer)
        }
        return url
    }

    private func loader(
        targetSampleRate: Int = 48000,
        resamplingMethod: AudioLoader.Configuration.ResamplingMethod = .none
    ) -> AudioLoader {
        AudioLoader(config: .init(
            targetSampleRate: Double(targetSampleRate),
            normalizationMode: .none,
            resamplingMethod: resamplingMethod))
    }

    /// Distinct, exactly representable values, so a dropped, repeated or averaged
    /// frame cannot go unnoticed.
    private func ramp(_ count: Int, period: Int = 9973, scale: Float = 1.0 / 16384) -> [Float] {
        (0..<count).map { Float($0 % period) * scale - 0.25 }
    }

    // MARK: - Mono

    /// `loadMonoBuffer` returns the file's frames, all of them, for every length.
    ///
    /// It used to decide whether its buffer was already mono by comparing the sample
    /// count with `Int(duration * sampleRate)`, where `duration` is itself
    /// `count / sampleRate`. That product rounds below `count` for about 8% of lengths
    /// at 22.05, 24, 44.1 and 48 kHz and about 1% at 8, 16 and 32 kHz; for those the
    /// buffer was taken for interleaved stereo and every pair of adjacent frames
    /// averaged into one, so the caller received half the audio at the unchanged rate.
    /// A whole number of seconds never tripped it, which is how it stayed hidden.
    ///
    /// The lengths below are ones where the product rounds down.
    func testMonoBufferKeepsEveryFrame() throws {
        let cases: [(sampleRate: Int, count: Int)] = [
            (8000, 8001), (16000, 16002), (22050, 22055), (24000, 24007),
            (32000, 32001), (44100, 44109), (48000, 48005),
            (44100, 176_401), (16000, 256_001),
        ]
        for (sampleRate, count) in cases {
            XCTAssertNotEqual(
                Int(Double(count) / Double(sampleRate) * Double(sampleRate)), count,
                "\(count) frames at \(sampleRate) Hz no longer exercises the rounding")
            let samples = ramp(count)
            let url = try writeWAV([samples], sampleRate: sampleRate)
            let loaded = try loader().loadMonoBuffer(from: url)
            XCTAssertEqual(loaded.sampleRate, sampleRate)
            XCTAssertEqual(loaded.samples.count, count, "\(count) frames at \(sampleRate) Hz")
            XCTAssertEqual(loaded.samples, samples, "\(count) frames at \(sampleRate) Hz")
            XCTAssertEqual(loaded.duration, Double(count) / Double(sampleRate))
        }
    }

    /// A whole number of seconds, which always worked.
    func testMonoBufferAtWholeSeconds() throws {
        let samples = ramp(32000)
        let url = try writeWAV([samples], sampleRate: 16000)
        XCTAssertEqual(try loader().loadMonoBuffer(from: url).samples, samples)
        XCTAssertEqual(try loader().loadBuffer(from: url).samples, samples)
    }

    // MARK: - Stereo

    /// A stereo file is mixed down: each frame is the mean of its channels.
    ///
    /// The loader used to keep channel 0 and drop the other, so anything panned right
    /// was lost and anything panned left came back at full level. Opposite signals in
    /// the two channels make the difference unmistakable: their mean is silence.
    func testStereoChannelsAreAveraged() throws {
        let count = 4801
        let left = [Float](repeating: 0.5, count: count)
        let right = [Float](repeating: -0.5, count: count)
        let url = try writeWAV([left, right], sampleRate: 48000)

        for loaded in [try loader().loadBuffer(from: url), try loader().loadMonoBuffer(from: url)] {
            XCTAssertEqual(loaded.sampleRate, 48000)
            XCTAssertEqual(loaded.samples.count, count)
            XCTAssertEqual(loaded.samples, [Float](repeating: 0, count: count))
        }
    }

    /// The mean, frame by frame, of two channels that have nothing in common.
    func testStereoMixKeepsBothChannels() throws {
        let count = 44109
        let left = ramp(count)
        let right = ramp(count, period: 7919, scale: -1.0 / 32768)
        let expected = zip(left, right).map { ($0 + $1) / 2 }
        let url = try writeWAV([left, right], sampleRate: 44100)

        let loaded = try loader().loadMonoBuffer(from: url)
        XCTAssertEqual(loaded.samples.count, count)
        XCTAssertEqual(loaded.samples, expected)
    }

    /// A channel that carries all of the signal comes back at half its level, as it
    /// does from any other mixdown; the other channel is no longer ignored.
    func testSignalInOneChannelOnly() throws {
        let count = 16002
        let signal = ramp(count)
        let silence = [Float](repeating: 0, count: count)
        let half = signal.map { $0 / 2 }

        let rightOnly = try writeWAV([silence, signal], sampleRate: 16000)
        XCTAssertEqual(try loader().loadBuffer(from: rightOnly).samples, half)
        let leftOnly = try writeWAV([signal, silence], sampleRate: 16000)
        XCTAssertEqual(try loader().loadBuffer(from: leftOnly).samples, half)
    }
}
