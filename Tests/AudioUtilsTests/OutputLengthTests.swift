//
//  OutputLengthTests.swift
//  AudioUtilsTests
//
//  One count of output frames for every resampler, and the samples at the end of the
//  output that the count brings in.
//

import XCTest
import AVFoundation
import MLX
@testable import AudioUtils

/// ``expectedOutputFrames(inputFrames:fromRate:toRate:)`` and the resamplers that size
/// their output with it.
///
/// There used to be three counts. The polyphase resampler and the loader's converter
/// rounded up, `expectedOutputFrames` rounded to the nearest frame, and the resamplers
/// on `MLXArray` truncated in single precision, so 96,037 frames taken from 24 kHz to
/// 16 kHz came back as 64,025 or 64,024 depending on the function.
final class OutputLengthTests: XCTestCase {

    /// Length, source rate and target rate. Most are a fraction of a frame over a
    /// whole number of output frames, where rounding down, to nearest and up differ.
    private let cases: [(count: Int, from: Int, to: Int)] = [
        (96_037, 24000, 16000),
        (1001, 48000, 16000),
        (1002, 48000, 16000),
        (1000, 16000, 24000),
        (4411, 44100, 48000),
        (4411, 44100, 16000),
        (4410, 44100, 22050),
        (37, 8000, 48000),
    ]

    private func noise(_ count: Int, seed: UInt32 = 12345) -> [Float] {
        var state = seed
        return (0..<count).map { _ in
            state = state &* 1_664_525 &+ 1_013_904_223
            return Float(Int32(bitPattern: state) >> 8) / 8_388_608
        }
    }

    /// The largest difference between two signals of the same length.
    ///
    /// A sample that is not a number makes the result one, and signals of different
    /// lengths are infinitely far apart, so that neither passes a comparison. `max`
    /// alone steps over a NaN, and `zip` over what one side has more of.
    private func largestDifference(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count else { return .infinity }
        var largest: Float = 0
        for (x, y) in zip(a, b) {
            let difference = abs(x - y)
            guard !difference.isNaN else { return .nan }
            largest = max(largest, difference)
        }
        return largest
    }

    /// Noise of `count` frames as a file at `rate`, read back through every
    /// resampling method of the loader: how many frames each returns at `target`.
    private func loadedCounts(frames count: Int, rate: Double, target: Double) throws -> [(String, Int)] {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("OutputLengthTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let url = directory.appendingPathComponent("input.wav")
        let format = try XCTUnwrap(AVAudioFormat(
            commonFormat: .pcmFormatFloat32, sampleRate: rate, channels: 1, interleaved: false))
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(
            pcmFormat: format, frameCapacity: AVAudioFrameCount(count)))
        buffer.frameLength = AVAudioFrameCount(count)
        let destination = try XCTUnwrap(buffer.floatChannelData)
        noise(count).withUnsafeBufferPointer {
            destination[0].update(from: $0.baseAddress!, count: count)
        }
        // The file is closed, and its header completed, when it is released.
        try autoreleasepool {
            let file = try AVAudioFile(
                forWriting: url, settings: format.settings,
                commonFormat: .pcmFormatFloat32, interleaved: false)
            try file.write(from: buffer)
        }

        let methods: [(String, AudioLoader.Configuration.ResamplingMethod)] = [
            ("auto", .auto),
            ("linear", .linear),
            ("cubic", .cubic),
            ("converter", .avAudioConverter(
                algorithm: AVSampleRateConverterAlgorithm_Mastering, quality: .max)),
        ]
        return try methods.map { name, method in
            let loader = AudioLoader(config: .init(
                targetSampleRate: target, normalizationMode: .none, resamplingMethod: method))
            return (name, try loader.loadBuffer(from: url).samples.count)
        }
    }

    // MARK: - The count

    func testCountIsTheRatioRoundedUp() {
        // 64,024 and two thirds.
        XCTAssertEqual(expectedOutputFrames(inputFrames: 96_037, fromRate: 24000, toRate: 16000), 64_025)
        // A whole number stays what it is.
        XCTAssertEqual(expectedOutputFrames(inputFrames: 48000, fromRate: 48000, toRate: 16000), 16000)
        // A third of a frame over, then two thirds, then the next whole number.
        XCTAssertEqual(expectedOutputFrames(inputFrames: 48001, fromRate: 48000, toRate: 16000), 16001)
        XCTAssertEqual(expectedOutputFrames(inputFrames: 48002, fromRate: 48000, toRate: 16000), 16001)
        XCTAssertEqual(expectedOutputFrames(inputFrames: 48003, fromRate: 48000, toRate: 16000), 16001)
        XCTAssertEqual(expectedOutputFrames(inputFrames: 48004, fromRate: 48000, toRate: 16000), 16002)
        // One frame has one output instant inside it, whatever the rates.
        XCTAssertEqual(expectedOutputFrames(inputFrames: 1, fromRate: 48000, toRate: 8000), 1)
        XCTAssertEqual(expectedOutputFrames(inputFrames: 1, fromRate: 8000, toRate: 48000), 6)
        XCTAssertEqual(expectedOutputFrames(inputFrames: 1000, fromRate: 44100, toRate: 44100), 1000)
    }

    func testNothingInNothingOut() {
        XCTAssertEqual(expectedOutputFrames(inputFrames: 0, fromRate: 48000, toRate: 16000), 0)
        XCTAssertEqual(expectedOutputFrames(inputFrames: -5, fromRate: 48000, toRate: 16000), 0)
        XCTAssertEqual(expectedOutputFrames(inputFrames: 100, fromRate: 0, toRate: 16000), 0)
        XCTAssertEqual(expectedOutputFrames(inputFrames: 100, fromRate: 48000, toRate: 0), 0)
        XCTAssertEqual(expectedOutputFrames(inputFrames: 100, fromRate: 48000.0, toRate: -1.0), 0)
        XCTAssertEqual(expectedOutputFrames(inputFrames: 100, fromRate: Double.infinity, toRate: 16000.0), 0)
        XCTAssertEqual(expectedOutputFrames(inputFrames: 100, fromRate: Double.nan, toRate: 16000.0), 0)
    }

    /// Lengths that single and double precision cannot hold.
    func testCountIsExactAtAnyLength() {
        // 3 * (2^24 + 1) frames is 2^24 + 1 frames at a third of the rate, a number
        // `Float` does not have.
        let single = (1 << 24) + 1
        XCTAssertEqual(expectedOutputFrames(inputFrames: 3 * single, fromRate: 48000, toRate: 16000), single)
        XCTAssertEqual(expectedOutputFrames(inputFrames: 3 * single + 1, fromRate: 48000, toRate: 16000), single + 1)
        // The same one step past what `Double` has.
        let double = (1 << 53) + 1
        XCTAssertEqual(expectedOutputFrames(inputFrames: 3 * double, fromRate: 48000, toRate: 16000), double)
        XCTAssertEqual(expectedOutputFrames(inputFrames: double, fromRate: 16000, toRate: 48000), 3 * double)
    }

    /// The count is of the ratio, however the two rates are written: in hertz, reduced
    /// to lowest terms, or as numbers that need not be whole.
    func testCountDoesNotDependOnHowTheRatioIsWritten() {
        for count in [1, 2, 146, 147, 148, 999, 1000, 1001, 44_101, 96_037] {
            let inHertz = expectedOutputFrames(inputFrames: count, fromRate: 44100, toRate: 48000)
            let reduced = expectedOutputFrames(inputFrames: count, fromRate: 147, toRate: 160)
            let fractional = expectedOutputFrames(inputFrames: count, fromRate: 44100.0, toRate: 48000.0)
            XCTAssertEqual(reduced, inHertz, "\(count) frames")
            XCTAssertEqual(fractional, inHertz, "\(count) frames")
        }
        // 96,000 frames at 48 kHz are 32,001 at 16,000.5 Hz exactly.
        XCTAssertEqual(expectedOutputFrames(inputFrames: 96_000, fromRate: 48000.0, toRate: 16000.5), 32_001)
        XCTAssertEqual(expectedOutputFrames(inputFrames: 96_001, fromRate: 48000.0, toRate: 16000.5), 32_002)
    }

    /// A rate that is not a whole number of hertz is counted as it was given.
    ///
    /// 240,000 frames at 48 kHz are 120,001 at 24,000.2 Hz and 120,002 at
    /// 24,000.4 Hz. On a grid of 1/1024 Hz the first rate is 24,000.2002 Hz, and in
    /// single precision the second is 24,000.4004 Hz: a frame more either way.
    func testFractionalRateIsCountedAsGiven() {
        XCTAssertEqual(expectedOutputFrames(inputFrames: 240_000, fromRate: 48000.0, toRate: 24000.2), 120_001)
        XCTAssertEqual(expectedOutputFrames(inputFrames: 240_000, fromRate: 48000.0, toRate: 24000.4), 120_002)
        // One input frame less still reaches into the last output frame, and one
        // more starts the next.
        XCTAssertEqual(expectedOutputFrames(inputFrames: 239_999, fromRate: 48000.0, toRate: 24000.2), 120_001)
        XCTAssertEqual(expectedOutputFrames(inputFrames: 240_001, fromRate: 48000.0, toRate: 24000.2), 120_002)
        // Neither rate whole: 44,100.5 Hz to half of it.
        XCTAssertEqual(expectedOutputFrames(inputFrames: 88_201, fromRate: 44100.5, toRate: 22050.25), 44_101)
        XCTAssertEqual(expectedOutputFrames(inputFrames: 88_202, fromRate: 44100.5, toRate: 22050.25), 44_101)
        XCTAssertEqual(expectedOutputFrames(inputFrames: 88_203, fromRate: 44100.5, toRate: 22050.25), 44_102)
        // 44,100.1 Hz is not exact in binary. Ten seconds are 441,001 frames, not one
        // more for what the nearest `Double` is over.
        XCTAssertEqual(expectedOutputFrames(inputFrames: 480_000, fromRate: 48000.0, toRate: 44100.1), 441_001)
        XCTAssertEqual(expectedOutputFrames(inputFrames: 1, fromRate: 48000.5, toRate: 8000.0), 1)
    }

    /// The interpolators and the converter on `MLXArray` take their rates in single
    /// precision and count with what they were given.
    func testArrayResamplersCountAFractionalRate() throws {
        let array = MLXArray(noise(240_000))
        let expected = expectedOutputFrames(
            inputFrames: 240_000, fromRate: Double(Float(48000)), toRate: Double(Float(24000.2)))
        XCTAssertEqual(expected, 120_001)
        let fromRate: Float = 48000
        let toRate: Float = 24000.2
        let linear = resampleLinear(array, fromRate: fromRate, toRate: toRate).shape[0]
        let cubic = resampleCubic(array, fromRate: fromRate, toRate: toRate).shape[0]
        let converter = try resampleAVAudioConverter(array, fromRate: fromRate, toRate: toRate).shape[0]
        XCTAssertEqual(linear, expected)
        XCTAssertEqual(cubic, expected)
        XCTAssertEqual(converter, expected)
    }

    // MARK: - The resamplers

    func testEveryResamplerReturnsThatManyFrames() throws {
        for (count, from, to) in cases {
            let label = "\(count) frames, \(from) -> \(to)"
            let expected = expectedOutputFrames(inputFrames: count, fromRate: from, toRate: to)
            let input = noise(count)
            let array = MLXArray(input)
            let fromRate = Float(from)
            let toRate = Float(to)

            XCTAssertEqual(resamplePolyphase(input, fromRate: from, toRate: to).count, expected, label)
            XCTAssertEqual(resampleFFmpeg(input, fromRate: from, toRate: to).count, expected, label)

            XCTAssertEqual(resampleLinear(array, fromRate: fromRate, toRate: toRate).shape, [expected], label)
            XCTAssertEqual(resampleCubic(array, fromRate: fromRate, toRate: toRate).shape, [expected], label)
            XCTAssertEqual(
                try resampleAVAudioConverter(array, fromRate: fromRate, toRate: toRate).shape, [expected], label)

            let audio = AudioData(samples: input, sampleRate: from, duration: Double(count) / Double(from))
            for quality in [ResamplingQuality.fast, .balanced, .high] {
                let resampled = try audio.resampled(to: to, quality: quality)
                XCTAssertEqual(resampled.samples.count, expected, "\(label), \(quality)")
            }
        }
    }

    /// The loader returns the same number of frames whichever method resamples.
    func testEveryLoaderMethodReturnsThatManyFrames() throws {
        for (name, count) in try loadedCounts(frames: 96_037, rate: 24000, target: 16000) {
            XCTAssertEqual(count, 64_025, name)
        }
    }

    /// And at rates that are not whole numbers of hertz, where the count stands on a
    /// whole number: 240,000 frames at 48 kHz are 120,001 at 24,000.2 Hz and 120,002
    /// at 24,000.4 Hz.
    ///
    /// Every method gets the rate as the loader holds it, in `Double`. A method that
    /// counted on a grid of 1/1024 Hz would return a frame more at the first rate,
    /// and one that took its rate in single precision a frame more at the second.
    func testEveryLoaderMethodCountsAFractionalRateTheSame() throws {
        for (name, count) in try loadedCounts(frames: 240_000, rate: 48000, target: 24000.2) {
            XCTAssertEqual(count, 120_001, "\(name), 24,000.2 Hz")
        }
        for (name, count) in try loadedCounts(frames: 240_000, rate: 48000, target: 24000.4) {
            XCTAssertEqual(count, 120_002, "\(name), 24,000.4 Hz")
        }
    }

    // MARK: - The interpolators on MLXArray

    /// The interpolators on `MLXArray` return what the ones on `[Float]` return, to the
    /// last frame.
    func testArrayInterpolatorsMatchTheFloatOnes() {
        for (count, from, to) in cases {
            let label = "\(count) frames, \(from) -> \(to)"
            let expected = expectedOutputFrames(inputFrames: count, fromRate: from, toRate: to)
            let input = noise(count)
            let array = MLXArray(input)
            let fromRate = Float(from)
            let toRate = Float(to)

            let linear = resampleLinear(array, fromRate: fromRate, toRate: toRate).asArray(Float.self)
            let floatLinear = resampleLinear(
                input, fromRate: fromRate, toRate: toRate, outputLength: expected)
            XCTAssertLessThan(largestDifference(linear, floatLinear), 1e-5, "linear, \(label)")

            let cubic = resampleCubic(array, fromRate: fromRate, toRate: toRate).asArray(Float.self)
            let floatCubic = resampleCubic(
                input, fromRate: fromRate, toRate: toRate, outputLength: expected)
            XCTAssertLessThan(largestDifference(cubic, floatCubic), 1e-5, "cubic, \(label)")
        }
    }

    /// A constant comes back as that constant in every frame.
    ///
    /// The cubic interpolator used to take zeros for the neighbours an edge does not
    /// have. Ten frames of 1 at twice the rate came back with 1.0625 one frame in from
    /// each end and 0.5 in the last frame.
    func testConstantStaysConstantAtTheEdges() {
        let constant = MLXArray([Float](repeating: 1, count: 10))
        let ratios: [(from: Float, to: Float)] = [(1, 2), (3, 2), (2, 3), (1, 6)]
        for (from, to) in ratios {
            let cubic = resampleCubic(constant, fromRate: from, toRate: to).asArray(Float.self)
            let linear = resampleLinear(constant, fromRate: from, toRate: to).asArray(Float.self)
            let ones = [Float](repeating: 1, count: cubic.count)
            XCTAssertEqual(linear.count, ones.count)
            XCTAssertLessThan(largestDifference(cubic, ones), 1e-6, "cubic, \(from) -> \(to)")
            XCTAssertLessThan(largestDifference(linear, ones), 1e-6, "linear, \(from) -> \(to)")
        }
    }

    /// Going up, the positions after the last sample hold it.
    ///
    /// The linear interpolator used to step back a sample there and keep the fraction:
    /// a ramp from 0 to 9 at twice the rate ended 8.5, 8, 8.5.
    func testLinearHoldsTheLastSample() {
        let ramp = MLXArray((0..<10).map { Float($0) })
        let output = resampleLinear(ramp, fromRate: 1, toRate: 2).asArray(Float.self)
        let expected = (0..<20).map { min(Float($0) / 2, 9) }
        XCTAssertEqual(output, expected)
    }

    /// Fewer than four frames are interpolated linearly, as on `[Float]`, and a single
    /// frame is repeated.
    func testInputsShorterThanACubic() {
        for count in 1...3 {
            let input = (0..<count).map { Float($0 + 1) }
            let expected = expectedOutputFrames(inputFrames: count, fromRate: 1, toRate: 4)
            let cubic = resampleCubic(MLXArray(input), fromRate: 1, toRate: 4).asArray(Float.self)
            let reference = resampleCubic(input, fromRate: 1, toRate: 4, outputLength: expected)
            XCTAssertEqual(cubic.count, expected)
            XCTAssertLessThan(largestDifference(cubic, reference), 1e-6, "\(count) frames")
        }
        let empty = MLXArray([Float]())
        XCTAssertEqual(resampleCubic(empty, fromRate: 48000, toRate: 16000).shape, [0])
        XCTAssertEqual(resampleLinear(empty, fromRate: 48000, toRate: 16000).shape, [0])
    }
}
