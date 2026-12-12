//
//  ResamplingTests.swift
//  AudioUtilsTests
//
//  The resamplers that take an MLXArray: their index arithmetic at lengths where single
//  precision stops being enough, and the path through Apple's converter.
//

import XCTest
import AVFoundation
import MLX
@testable import AudioUtils

/// - Note: These need MLX's Metal library, which SwiftPM cannot build. Run them with
///   `xcodebuild test -scheme AudioUtils-Package -destination 'platform=macOS'`;
///   `swift test` fails to load the default metallib before reaching any assertion.
final class ResamplingTests: XCTestCase {

    /// Past 2^24 output frames the source position must still advance one frame at a
    /// time.
    ///
    /// The positions used to be `MLXArray(0..<outputLength).asType(.float32) / ratio`.
    /// `Float` represents every integer up to 2^24 and then every second one, so beyond
    /// that the index stalls and rounding pushes others a frame too far - the result
    /// duplicates some input frames and skips others. Measured on the old code at
    /// 2^24 + 8 frames, the last indices came out
    /// `[…216, …216, …218, …220, …220, …220, …222, …224]` where they should have been
    /// consecutive: two frames repeated three times, three never read, and a final index
    /// one past the end. 2^24 frames is 5m49s at 48 kHz, an ordinary song, and
    /// `AudioLoader` resamples through here.
    ///
    /// Checked directly on the index arithmetic rather than through a resampler, because
    /// the identity below already covers the sample path and this keeps the expensive
    /// part - two arrays of 2^24 elements - to one allocation each.
    func testSourcePositionsStayExactPastSinglePrecisionIntegers() {
        let outputLength = (1 << 24) + 8
        let (indices, fractions) = sourcePositions(
            outputLength: outputLength, fromRate: 48000, toRate: 48000
        )

        let tail = indices[(outputLength - 8)...].asArray(Int32.self)
        XCTAssertEqual(tail, (Int32(outputLength - 8)..<Int32(outputLength)).map { $0 })

        // At equal rates nothing is ever between two frames.
        XCTAssertEqual(MLX.max(MLX.abs(fractions)).item(Float.self), 0)
    }

    /// The same, for a ratio whose step is not a whole frame.
    ///
    /// 48 kHz -> 44.1 kHz steps 1.0884... source frames per output frame, so the index
    /// advances by 1 or 2 and the fraction has to carry the rest. Both are checked
    /// against the exact rational, evaluated in `Double` on the host.
    func testSourcePositionsMatchExactRationalAtFractionalStep() {
        let outputLength = (1 << 24) + 8
        let (indices, fractions) = sourcePositions(
            outputLength: outputLength, fromRate: 48000, toRate: 44100
        )

        let start = outputLength - 8
        let tailIndices = indices[start...].asArray(Int32.self)
        let tailFractions = fractions[start...].asArray(Float.self)

        for offset in 0..<8 {
            let i = start + offset
            let position = Double(i) * 48000 / 44100
            let expectedIndex = Int32(position.rounded(.down))
            XCTAssertEqual(
                tailIndices[offset], expectedIndex,
                "index at frame \(i)"
            )
            XCTAssertEqual(
                Double(tailFractions[offset]), position - position.rounded(.down),
                accuracy: 1e-6,
                "fraction at frame \(i)"
            )
        }
    }

    /// At equal rates cubic interpolation must return the input, at any length.
    ///
    /// The signal is a sawtooth of distinct values rather than a ramp, because a ramp
    /// long enough to cross 2^24 cannot be stored in `Float` either - the data would
    /// lose the precision the test is trying to measure in the index.
    ///
    /// Allocates ~270 MB and is the most expensive test here; it earns it by exercising
    /// the gather the defect actually corrupted.
    func testCubicIsIdentityAtEqualRatesPastSinglePrecisionIntegers() {
        let count = (1 << 24) + 4096
        let period = 997
        var input = [Float](repeating: 0, count: count)
        for i in 0..<count {
            input[i] = Float(i % period) * 0.001
        }

        let output = resampleCubic(MLXArray(input), fromRate: 48000, toRate: 48000)
        XCTAssertEqual(output.shape[0], count)

        let difference = MLX.max(MLX.abs(output - MLXArray(input))).item(Float.self)
        XCTAssertEqual(difference, 0, "cubic resampling at equal rates is not the identity")
    }

    // MARK: - Apple's converter

    private func tone(_ frequency: Double, count: Int) -> [Float] {
        (0..<count).map { Float(0.5 * sin(2 * Double.pi * frequency * Double($0) / 48000)) }
    }

    private func rootMeanSquare(_ samples: ArraySlice<Float>) -> Double {
        (samples.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(samples.count)).squareRoot()
    }

    /// The largest magnitude. A sample that is not a number makes the result one,
    /// which no comparison passes; `max` alone would step over it.
    private func peak(_ samples: ArraySlice<Float>) -> Float {
        samples.reduce(0) { $1.isNaN ? .nan : max($0, abs($1)) }
    }

    /// `.high` is the Mastering algorithm at the highest quality, sample for sample
    /// what the `[Float]` function returns for those settings.
    func testHighQualityIsTheMasteringConverter() throws {
        let input = tone(440, count: 48000)
        let output = try resample(MLXArray(input), fromRate: 48000, toRate: 16000, quality: .high)
        let expected = try resampleAVAudioConverter(
            input, fromRate: 48000, toRate: 16000,
            algorithm: AVSampleRateConverterAlgorithm_Mastering, quality: .max,
            expectedLength: 16000)
        XCTAssertEqual(output.asArray(Float.self), expected)
    }

    /// The end of the output is the end of the input.
    ///
    /// The converter's filter looks ahead, so at the end of its input it asks for more.
    /// It used to be handed the same samples again every time it asked, and what the
    /// input opened with came back in the last samples of the output: 0.9 held for 5 ms
    /// and then silence ended with a tail that reached 0.039.
    func testConverterDoesNotReadItsInputAgainAtItsEnd() throws {
        var input = [Float](repeating: 0, count: 48000)
        for index in 0..<240 { input[index] = 0.9 }

        let output = try resampleAVAudioConverter(MLXArray(input), fromRate: 48000, toRate: 16000)
            .asArray(Float.self)

        XCTAssertEqual(output.count, 16000)
        let tail = peak(output.suffix(64))
        XCTAssertLessThan(tail, 1e-6, "the tail carries the start of the input")
        // The 5 ms that were there are still where they were.
        XCTAssertEqual(rootMeanSquare(output[20..<60]), 0.9, accuracy: 0.05)
    }

    /// Going down, nothing above the new Nyquist frequency comes back, and what is
    /// below it keeps its level.
    ///
    /// With the converter left on its own settings a 10 kHz tone taken from 48 kHz to
    /// 16 kHz came back 31 dB down, as a tone at 6 kHz, and a 7 kHz tone lost 5 dB.
    func testConverterKeepsThePassbandAndRejectsTheRest() throws {
        let level = 0.5 / 2.0.squareRoot()

        let above = try resampleAVAudioConverter(
            MLXArray(tone(10_000, count: 48000)), fromRate: 48000, toRate: 16000
        ).asArray(Float.self)
        XCTAssertLessThan(rootMeanSquare(above[4000..<12000]), level * 1e-5)

        let below = try resampleAVAudioConverter(
            MLXArray(tone(7000, count: 48000)), fromRate: 48000, toRate: 16000
        ).asArray(Float.self)
        XCTAssertEqual(rootMeanSquare(below[4000..<12000]), level, accuracy: level * 1e-3)
    }

    /// An array that is not single precision is converted, not reinterpreted.
    func testConverterTakesOtherElementTypes() throws {
        let input = tone(440, count: 4800)
        let single = try resampleAVAudioConverter(MLXArray(input), fromRate: 48000, toRate: 16000)
        let half = try resampleAVAudioConverter(
            MLXArray(input).asType(.float16), fromRate: 48000, toRate: 16000)
        XCTAssertEqual(half.shape, single.shape)
        let differences: [Float] = (half - single).asArray(Float.self)
        XCTAssertLessThan(peak(differences[...]), 1e-3)
    }
}
