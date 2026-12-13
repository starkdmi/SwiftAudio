//
//  FbankTests.swift
//  AudioUtilsTests
//
//  Kaldi filterbank features against stored reference output.
//

import XCTest
import MLX
@testable import AudioUtils

/// Pins ``Fbank/computeFbank(_:args:)`` to `torchaudio.compliance.kaldi.fbank`
/// (torchaudio 2.6.0) with its defaults and dither off.
///
/// The input comes from a linear congruential generator and is made of 16-bit integers,
/// so both sides hold the same samples without a file. 1,600 of them at 16 kHz with a
/// 25 ms window and a 10 ms shift make eight frames, and eight mel bins keep the whole
/// output small enough to store.
///
/// The window decides how much of a frame's first sample reaches the features. Hann
/// and Povey windows are zero there. A Hamming window is 0.08 and a rectangular one
/// is 1, so those two are the ones stored.
final class FbankTests: XCTestCase {

    private func noise(_ count: Int, seed: UInt32 = 12345) -> [Float] {
        var state = seed
        return (0..<count).map { _ in
            state = state &* 1_664_525 &+ 1_013_904_223
            return Float(Int32(bitPattern: state) >> 16)
        }
    }

    /// Features of the noise, eight frames of eight bands. From `silentFrom` on the
    /// signal is zeros.
    private func features(window: String, dither: Float = 0, silentFrom: Int = 1600) -> [[Float]] {
        let args = Fbank.Args(
            samplingRate: 16000, winLen: 400, winInc: 160, numMels: 8, winType: window)
        var signal = noise(1600)
        for index in silentFrom..<1600 { signal[index] = 0 }
        let output = Fbank.computeFbank(MLXArray(signal), args: args, dither: dither)
        XCTAssertEqual(output.shape, [8, 8])
        let flat = output.asArray(Float.self)
        return (0..<8).map { Array(flat[($0 * 8)..<($0 * 8 + 8)]) }
    }

    /// The largest difference between two tables of the same shape.
    ///
    /// A value that is not a number makes the result one, and tables of different
    /// shapes are infinitely far apart, so that neither passes a comparison. `max`
    /// alone steps over a NaN, and `zip` over what one side has more of.
    private func largestDifference(_ a: [[Float]], _ b: [[Float]]) -> Float {
        guard a.count == b.count else { return .infinity }
        var largest: Float = 0
        for (rowA, rowB) in zip(a, b) {
            guard rowA.count == rowB.count else { return .infinity }
            for (x, y) in zip(rowA, rowB) {
                let difference = abs(x - y)
                guard !difference.isNaN else { return .nan }
                largest = max(largest, difference)
            }
        }
        return largest
    }

    func testNoiseGenerator() {
        let expected: [Float] = [1337, 1084, -29940, -23927, -5897, 7370]
        XCTAssertEqual(noise(6), expected)
    }

    /// Leaving the first sample of each frame without pre-emphasis moves these by up
    /// to 0.0155.
    func testHammingWindowMatchesKaldi() {
        let expected: [[Float]] = [
            [22.44887, 23.66575, 25.22439, 26.55101, 28.03257, 28.56725, 29.38485, 30.04322],
            [22.35105, 23.65466, 25.65541, 26.56934, 27.63292, 28.77581, 29.34661, 29.86140],
            [22.56670, 23.68585, 25.05017, 26.38014, 27.54967, 28.37914, 29.53277, 29.99990],
            [22.07061, 24.51752, 25.50492, 26.83861, 27.66901, 28.47560, 29.56676, 30.14287],
            [22.32726, 24.70110, 25.46750, 26.52446, 27.83475, 28.42222, 29.59939, 29.94040],
            [22.61229, 24.21656, 25.44135, 26.62261, 27.46400, 28.44214, 29.50162, 30.03745],
            [22.52437, 24.33695, 25.30039, 26.68932, 27.30339, 28.48083, 29.48308, 30.00737],
            [22.77677, 23.99298, 25.05496, 26.81331, 27.73326, 28.59313, 29.47039, 30.04232],
        ]
        let difference = largestDifference(features(window: "hamming"), expected)
        XCTAssertLessThan(difference, 1e-4)
    }

    /// Leaving the first sample of each frame without pre-emphasis moves these by up
    /// to 0.45.
    func testRectangularWindowMatchesKaldi() {
        let expected: [[Float]] = [
            [23.83372, 24.81414, 26.25583, 27.53278, 28.90648, 29.65303, 30.24963, 30.89333],
            [23.73170, 24.68555, 26.29306, 27.49417, 28.64852, 29.53114, 30.24317, 30.85431],
            [24.13572, 25.13814, 26.54020, 27.56276, 28.45190, 29.41952, 30.44814, 30.93780],
            [23.29434, 25.45267, 26.19790, 27.49957, 28.68986, 29.25580, 30.46394, 30.98811],
            [24.13746, 25.55216, 26.41332, 27.69057, 28.55923, 29.37568, 30.48890, 30.94906],
            [23.67650, 25.38005, 26.31268, 27.48492, 28.38871, 29.32481, 30.42701, 30.91288],
            [23.79591, 25.18063, 26.24035, 27.61490, 28.50222, 29.49289, 30.37799, 30.95780],
            [23.74168, 25.10172, 25.99600, 27.78139, 28.56905, 29.45952, 30.40203, 31.01037],
        ]
        let difference = largestDifference(features(window: "rectangular"), expected)
        XCTAssertLessThan(difference, 1e-4)
    }

    /// A band without energy is floored at Kaldi's `FLT_EPSILON` before its logarithm.
    ///
    /// Silence has no energy in any band, and torchaudio returns -15.94238 for every
    /// feature of it. The floor here was 1e-8, and they came out at -18.42068.
    ///
    /// The signal is silent throughout because of how MLX takes the FFT of several
    /// frames: two at a time, so that a silent frame next to a loud one comes back
    /// with the loud one's rounding error, 2e-7 of its size, where its zeros were.
    /// Its features are then some way above the floor, and which frames are taken
    /// together is not this package's to say.
    func testSilenceIsAtKaldisFloor() {
        let silent = features(window: "hamming", silentFrom: 0)
        let expected = [[Float]](repeating: [Float](repeating: -15.94238, count: 8), count: 8)
        XCTAssertLessThan(largestDifference(silent, expected), 1e-5)
    }

    // With a packed real FFT, a loud first frame can contaminate its
    // silent neighbor even when that second frame contains only dither.
    func testIndependentFFTIsolatesAdjacentFrames() throws {
        let args = Fbank.Args(
            samplingRate: 48_000, winLen: 1920, winInc: 384, numMels: 60,
            winType: "hamming", independentFFT: true)
        let length = args.winLen + args.winInc
        let input = MLXArray(noise(args.winInc) + [Float](repeating: 0, count: args.winLen))
        let silent = MLXArray.zeros([length])
        let draws = MLXArray(noise(2 * args.winLen, seed: 17)).reshaped(2, args.winLen) / 32768
        for scale: Float in [0, 1] {
            let dither = draws * scale
            let actual = try Fbank.computeFbank(input, args: args, ditherSamples: dither)
            let expected = try Fbank.computeFbank(silent, args: args, ditherSamples: dither)
            XCTAssertEqual(actual.shape, [2, args.numMels])
            XCTAssertGreaterThan(MLX.abs(actual[0] - expected[0]).max().item(Float.self), 1)
            XCTAssertEqual(actual[1].asArray(Float.self), expected[1].asArray(Float.self))
        }
    }

    func testDitherReplayWithoutCompleteFrames() throws {
        let args = Fbank.Args(winLen: 400, winInc: 160, numMels: 8, winType: "hamming")
        let draws = MLXArray.zeros([0, args.winLen])
        for count in [0, 1, args.winLen - 1] {
            let signal = MLXArray.zeros([count])
            let replay = try Fbank.computeFbank(signal, args: args, ditherSamples: draws)
            XCTAssertEqual(replay.shape, [0, args.numMels])
            XCTAssertEqual(replay.shape, Fbank.computeFbank(signal, args: args, dither: 1).shape)
        }
        let fullFrame = MLXArray.zeros([args.winLen])
        XCTAssertThrowsError(try Fbank.computeFbank(fullFrame, args: args, ditherSamples: draws))
    }

    func testDitherSamplesAreAddedBeforeWindowing() throws {
        let args = Fbank.Args(winLen: 400, winInc: 160, numMels: 8, winType: "hamming")
        let signal = MLXArray(noise(560))
        let draws = MLXArray(noise(800, seed: 17)).reshaped(2, 400)
        let actual = try Fbank.computeFbank(signal, args: args, ditherSamples: draws)
        for i in 0..<2 {
            let start = 160 * i
            let frame = signal[start..<(start + 400)] + draws[i]
            let expected = Fbank.computeFbank(frame, args: args, dither: 0)
            let error = MLX.abs(actual[i] - expected[0]).max().item(Float.self)
            XCTAssertLessThan(error, 0.0001)
        }
        XCTAssertThrowsError(try Fbank.computeFbank(signal, args: args, ditherSamples: draws[0]))
    }

    /// The public entry point dithers as Kaldi does by default, with noise of one
    /// unit. On samples in the 16-bit range that is far below the signal: the features
    /// move, and by little.
    func testDefaultDitherIsSmallOn16BitSamples() {
        let args = Fbank.Args(
            samplingRate: 16000, winLen: 400, winInc: 160, numMels: 8, winType: "hamming")
        let output = Fbank.computeFbank(MLXArray(noise(1600)), args: args)
        let flat = output.asArray(Float.self)
        let dithered = (0..<8).map { Array(flat[($0 * 8)..<($0 * 8 + 8)]) }
        let difference = largestDifference(dithered, features(window: "hamming"))
        XCTAssertGreaterThan(difference, 0)
        XCTAssertLessThan(difference, 5e-3)
    }
}
