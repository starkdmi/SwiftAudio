//
//  FloatResamplingTests.swift
//  AudioUtilsTests
//
//  Index arithmetic, at lengths where single precision stops being enough.
//

import XCTest
@testable import AudioUtils

final class FloatResamplingTests: XCTestCase {

    /// Past 2^24 output frames the source position must still advance one frame at a
    /// time.
    ///
    /// `Float` represents every integer up to 2^24 and then every second one, so a
    /// position computed as `Float(i) / ratio` stops changing between consecutive
    /// outputs: the result duplicates source frames and skips others. 2^24 frames is
    /// 5m49s at 48 kHz, which is an ordinary song.
    ///
    /// Checked as an identity: at equal rates every output frame must be its input
    /// frame. The signal is a sawtooth of distinct values rather than a ramp, because
    /// a ramp long enough to cross 2^24 cannot be stored in `Float` either - the data
    /// would lose the precision the test is trying to measure in the index.
    ///
    /// This allocates ~135 MB and is the most expensive test here; it earns it by
    /// failing loudly on the exact arithmetic that made it necessary.
    func testPositionsStayExactPastSinglePrecisionIntegers() {
        let count = (1 << 24) + 4096
        let period = 997
        var input = [Float](repeating: 0, count: count)
        for i in 0..<count {
            input[i] = Float(i % period) * 0.001
        }

        let output = resampleLinear(
            input, fromRate: 48000, toRate: 48000, outputLength: count
        )

        XCTAssertEqual(output.count, count)

        var firstMismatch = -1
        for i in 0..<count where output[i] != input[i] {
            firstMismatch = i
            break
        }
        XCTAssertEqual(
            firstMismatch, -1,
            firstMismatch < 0 ? "" : "output diverges from input at frame \(firstMismatch) "
                + "(\(String(format: "%.1f", Double(firstMismatch) / 48000)) s in): "
                + "\(output[firstMismatch]) vs \(input[firstMismatch])"
        )
    }
}
