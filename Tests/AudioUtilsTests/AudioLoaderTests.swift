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

    private func tone(_ frequency: Double, sampleRate: Int, count: Int, amplitude: Double = 0.5) -> [Float] {
        (0..<count).map {
            Float(amplitude * sin(2 * Double.pi * frequency * Double($0) / Double(sampleRate)))
        }
    }

    private func rootMeanSquare(_ samples: ArraySlice<Float>) -> Double {
        (samples.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(samples.count)).squareRoot()
    }

    /// Level of `samples` at `frequency`, in dB relative to a sinusoid of amplitude 1:
    /// the projection onto that frequency under a Hann window, which keeps the leakage
    /// of the other components far below what is measured here.
    private func level(of samples: ArraySlice<Float>, at frequency: Double, sampleRate: Double) -> Double {
        let count = samples.count
        var real = 0.0
        var imaginary = 0.0
        var windowSum = 0.0
        for (offset, sample) in samples.enumerated() {
            let window = 0.5 - 0.5 * cos(2 * Double.pi * Double(offset) / Double(count))
            let phase = 2 * Double.pi * frequency * Double(offset) / sampleRate
            real += window * Double(sample) * cos(phase)
            imaginary -= window * Double(sample) * sin(phase)
            windowSum += window
        }
        let amplitude = 2 * (real * real + imaginary * imaginary).squareRoot() / windowSum
        return 20 * log10(max(amplitude, 1e-12))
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

    // MARK: - Sample rate conversion through AVAudioConverter

    /// The end of the output is the end of the file.
    ///
    /// The converter asks for more input when it reaches the end of what it was given,
    /// because its filter looks ahead. The loader used to answer every request with the
    /// whole file again, so the look-ahead at the end of the file was the start of the
    /// file, and whatever the file opened with leaked into its last samples: 0.9 held
    /// for 5 ms and then silence came back with a tail that reached 0.3.
    func testConverterDoesNotReadTheFileAgainAtItsEnd() throws {
        var samples = [Float](repeating: 0, count: 48000)
        for index in 0..<240 { samples[index] = 0.9 }
        let url = try writeWAV([samples], sampleRate: 48000)

        let settings: [(String, AVAudioQuality)] = [
            (AVSampleRateConverterAlgorithm_Normal, .high),
            (AVSampleRateConverterAlgorithm_Mastering, .max),
        ]
        for (algorithm, quality) in settings {
            let loaded = try loader(
                targetSampleRate: 16000,
                resamplingMethod: .avAudioConverter(algorithm: algorithm, quality: quality)
            ).loadBuffer(from: url)

            XCTAssertEqual(loaded.sampleRate, 16000)
            XCTAssertEqual(loaded.samples.count, 16000)
            let tail = loaded.samples.suffix(64).map { abs($0) }.max() ?? 1
            XCTAssertLessThan(tail, 1e-6, "\(algorithm): the tail carries the start of the file")
            // The 5 ms that were there are still where they were.
            XCTAssertEqual(rootMeanSquare(loaded.samples[20..<60]), 0.9, accuracy: 0.05, algorithm)
            XCTAssertLessThan(loaded.samples[400...].map { abs($0) }.max() ?? 1, 1e-3, algorithm)
        }
    }

    /// A signal that runs to the last frame is converted to the last frame: the
    /// converter is drained, not cut off where its first pass stopped.
    func testConverterKeepsTheEndOfTheSignal() throws {
        let samples = tone(440, sampleRate: 48000, count: 48005)
        let url = try writeWAV([samples], sampleRate: 48000)

        let loaded = try loader(
            targetSampleRate: 16000,
            resamplingMethod: .avAudioConverter(
                algorithm: AVSampleRateConverterAlgorithm_Mastering, quality: .max)
        ).loadBuffer(from: url)

        // 48,005 frames is two thirds of a frame over 16,001, and lengths round up.
        XCTAssertEqual(loaded.samples.count, 16002)
        let level = 0.5 / 2.0.squareRoot()
        XCTAssertEqual(rootMeanSquare(loaded.samples[8000..<12000]), level, accuracy: 0.001)
        XCTAssertEqual(rootMeanSquare(loaded.samples.suffix(400).dropLast(40)), level, accuracy: 0.01)
    }

    // MARK: - The default method

    /// With no method named, the loader resamples with the band-limited sinc, in both
    /// directions: the file's samples through `resamplePolyphase`, bit for bit.
    func testDefaultMethodIsTheBandLimitedSinc() throws {
        for (from, to) in [(48000, 16000), (44100, 16000), (22050, 16000), (16000, 48000), (16000, 44100)] {
            let samples = zip(tone(440, sampleRate: from, count: from + 7),
                              tone(0.31 * Double(from), sampleRate: from, count: from + 7)).map { $0 + $1 }
            let url = try writeWAV([samples], sampleRate: from)

            let loaded = try AudioLoader(config: .init(
                targetSampleRate: Double(to), normalizationMode: .none)).loadBuffer(from: url)
            XCTAssertEqual(loaded.sampleRate, to)
            XCTAssertEqual(loaded.samples, resamplePolyphase(samples, fromRate: from, toRate: to), "\(from) -> \(to)")
        }
    }

    /// Going down, what the new rate cannot hold is removed and the rest is left alone.
    ///
    /// 10 kHz does not exist at 16 kHz; unfiltered it comes back as 6 kHz. The default
    /// used to be `AVAudioConverter`'s Normal algorithm, which is 1.4 dB down at 6.4 kHz
    /// and 6 dB down at 7.2 kHz, inside the band it is supposed to keep.
    func testDefaultMethodGoingDown() throws {
        let count = 96_000
        let mixture = [1000.0, 6400.0, 10_000.0].map { tone($0, sampleRate: 48000, count: count, amplitude: 0.25) }
        let samples = (0..<count).map { mixture[0][$0] + mixture[1][$0] + mixture[2][$0] }
        let url = try writeWAV([samples], sampleRate: 48000)

        let loaded = try loader(targetSampleRate: 16000, resamplingMethod: .auto).loadBuffer(from: url)
        XCTAssertEqual(loaded.samples.count, 32_000)
        let middle = loaded.samples[4000..<28_000]
        let unchanged = 20 * log10(0.25)
        XCTAssertEqual(level(of: middle, at: 1000, sampleRate: 16000), unchanged, accuracy: 0.01)
        XCTAssertEqual(level(of: middle, at: 6400, sampleRate: 16000), unchanged, accuracy: 0.01)
        XCTAssertLessThan(level(of: middle, at: 6000, sampleRate: 16000), unchanged - 100)
    }

    /// Going up, the band arrives at the level it had and nothing is added above it.
    ///
    /// The default used to be Catmull-Rom interpolation, which has no filter. A 6.4 kHz
    /// tone taken from 16 to 48 kHz came out 2.9 dB down, with an image at 9.6 kHz only
    /// 8 dB below it.
    func testDefaultMethodGoingUp() throws {
        let samples = tone(6400, sampleRate: 16000, count: 32_000, amplitude: 0.25)
        let url = try writeWAV([samples], sampleRate: 16000)

        let loaded = try loader(targetSampleRate: 48000, resamplingMethod: .auto).loadBuffer(from: url)
        XCTAssertEqual(loaded.samples.count, 96_000)
        let middle = loaded.samples[12_000..<84_000]
        let unchanged = 20 * log10(0.25)
        XCTAssertEqual(level(of: middle, at: 6400, sampleRate: 48000), unchanged, accuracy: 0.01)
        XCTAssertLessThan(level(of: middle, at: 9600, sampleRate: 48000), unchanged - 100)
    }

    /// A rate that is not a whole number has no rational ratio for the polyphase
    /// filter, and goes through `AVAudioConverter` at Mastering quality: still
    /// band-limited, and still ending where the file ends.
    func testDefaultMethodWithAFractionalRate() throws {
        let count = 96_000
        var samples = zip(tone(1000, sampleRate: 48000, count: count, amplitude: 0.25),
                          tone(10_000, sampleRate: 48000, count: count, amplitude: 0.25)).map { $0 + $1 }
        for index in (count - 4800)..<count { samples[index] = 0 }
        let url = try writeWAV([samples], sampleRate: 48000)

        let loaded = try AudioLoader(config: .init(
            targetSampleRate: 16000.5, normalizationMode: .none)).loadBuffer(from: url)
        XCTAssertEqual(loaded.samples.count, Int((Double(count) * 16000.5 / 48000).rounded(.up)))
        let middle = loaded.samples[4000..<26_000]
        let unchanged = 20 * log10(0.25)
        XCTAssertEqual(level(of: middle, at: 1000, sampleRate: 16000.5), unchanged, accuracy: 0.01)
        XCTAssertLessThan(level(of: middle, at: 6000.5, sampleRate: 16000.5), unchanged - 100)
        XCTAssertLessThan(loaded.samples.suffix(64).map { abs($0) }.max() ?? 1, 1e-6)
    }
}
