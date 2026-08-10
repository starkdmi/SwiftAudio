//
//  FiltersTests.swift
//  AudioUtilsTests
//
//  Butterworth design and zero-phase IIR filtering.
//
//  These did not exist while the filters ran a serial recurrence on a single
//  Metal thread, which is how that survived. They are written against properties
//  the filter must have - passband gain, stopband rejection, zero phase,
//  numerical agreement with a Double reference - rather than against recorded
//  output, so they stay meaningful if the backend changes again.
//

import MLX
import XCTest
@testable import AudioUtils

final class FiltersTests: XCTestCase {

    private let fs: Float = 48000

    // MARK: - Helpers

    private func tone(_ hz: Float, count: Int = 48000, amplitude: Float = 1.0) -> [Float] {
        (0..<count).map { amplitude * sin(2 * .pi * hz * Float($0) / fs) }
    }

    /// Peak amplitude away from the edges, where the filter has settled.
    private func settledPeak(_ x: [Float], margin: Int = 4800) -> Float {
        guard x.count > 2 * margin else { return x.map { abs($0) }.max() ?? 0 }
        return x[margin..<(x.count - margin)].map { abs($0) }.max() ?? 0
    }

    private func snr(_ reference: [Double], _ candidate: [Float]) -> Double {
        var signal = 0.0, error = 0.0
        for i in 0..<min(reference.count, candidate.count) {
            signal += reference[i] * reference[i]
            let d = reference[i] - Double(candidate[i])
            error += d * d
        }
        return 10 * log10(signal / max(error, 1e-300))
    }

    /// An independent Double implementation of the whole `filtfilt`, written out
    /// here rather than shared with the implementation so that a mistake in one
    /// does not silently excuse the same mistake in the other.
    private func referenceFiltfilt(_ b: [Double], _ a: [Double], _ x: [Double]) -> [Double] {
        let padlen = min(3 * max(a.count, b.count), x.count - 1)
        var ext = [Double]()
        let x0 = x[0], xn = x[x.count - 1]
        for i in stride(from: padlen, to: 0, by: -1) { ext.append(2 * x0 - x[i]) }
        ext.append(contentsOf: x)
        for i in stride(from: x.count - 2, to: x.count - padlen - 2, by: -1) {
            ext.append(2 * xn - x[i])
        }

        let n = max(b.count, a.count)
        var zi = [Double](repeating: 0, count: n - 1)
        let sumA = a.reduce(0, +), sumB = b.reduce(0, +)
        if abs(sumA) > 1e-6 {
            let dcGain = sumB / sumA
            for i in 0..<(n - 1) { zi[i] = dcGain * (Double(n - 1 - i) / Double(n - 1)) * b[0] }
        }

        func pass(_ input: [Double]) -> [Double] {
            var y = [Double](repeating: 0, count: input.count)
            var z = zi.map { $0 * input[0] }
            for i in 0..<input.count {
                let xv = input[i]
                let yv = b[0] * xv + z[0]
                for j in 0..<(n - 2) { z[j] = b[j + 1] * xv + z[j + 1] - a[j + 1] * yv }
                z[n - 2] = b[n - 1] * xv - a[n - 1] * yv
                y[i] = yv
            }
            return y
        }

        let forward = pass(ext)
        let backward = pass(Array(forward.reversed()))
        return Array(backward.reversed()[padlen..<(backward.count - padlen)])
    }

    private func coefficients(
        order: Int = 4, cutoff: Float, type: String
    ) throws -> (MLXArray, MLXArray) {
        let (b, a) = try butterworth(order: order, cutoff: cutoff / (fs / 2), filterType: type)
        eval(b, a)
        return (b, a)
    }

    // MARK: - Design

    func testButterworthLowpassIsUnityAtDC() throws {
        let (b, a) = try coefficients(cutoff: 4000, type: "low")
        // A lowpass Butterworth has unity gain at z = 1, i.e. sum(b)/sum(a) == 1.
        let gain = MLX.sum(b).item(Float.self) / MLX.sum(a).item(Float.self)
        XCTAssertEqual(gain, 1.0, accuracy: 1e-4)
    }

    func testButterworthHighpassIsUnityAtNyquist() throws {
        let (b, a) = try coefficients(cutoff: 4000, type: "high")
        let bv = b.asArray(Float.self), av = a.asArray(Float.self)
        // Gain at z = -1 is the alternating sum.
        let bSum = bv.enumerated().reduce(Float(0)) { $0 + ($1.offset % 2 == 0 ? $1.element : -$1.element) }
        let aSum = av.enumerated().reduce(Float(0)) { $0 + ($1.offset % 2 == 0 ? $1.element : -$1.element) }
        XCTAssertEqual(bSum / aSum, 1.0, accuracy: 1e-4)
    }

    func testUnsupportedFilterTypeThrows() {
        XCTAssertThrowsError(try butterworth(order: 4, cutoff: 0.2, filterType: "bandstop"))
    }

    // MARK: - Response

    func testLowpassPassesBelowAndRejectsAbove() throws {
        let passed = try lowpassFilter(MLXArray(tone(500)), cutoff: 4000, fs: fs).asArray(Float.self)
        XCTAssertEqual(settledPeak(passed), 1.0, accuracy: 0.02, "500 Hz should pass a 4 kHz lowpass")

        let rejected = try lowpassFilter(MLXArray(tone(12000)), cutoff: 4000, fs: fs).asArray(Float.self)
        XCTAssertLessThan(settledPeak(rejected), 0.02, "12 kHz should be well rejected")
    }

    func testHighpassPassesAboveAndRejectsBelow() throws {
        let passed = try highpassFilter(MLXArray(tone(12000)), cutoff: 4000, fs: fs).asArray(Float.self)
        XCTAssertEqual(settledPeak(passed), 1.0, accuracy: 0.02)

        let rejected = try highpassFilter(MLXArray(tone(500)), cutoff: 4000, fs: fs).asArray(Float.self)
        XCTAssertLessThan(settledPeak(rejected), 0.02)
    }

    func testBandpassKeepsOnlyTheBand() throws {
        for (hz, shouldPass) in [(200 as Float, false), (2000, true), (15000, false)] {
            let out = try bandpassFilter(
                MLXArray(tone(hz)), lowCutoff: 1000, highCutoff: 5000, fs: fs
            ).asArray(Float.self)
            if shouldPass {
                XCTAssertEqual(settledPeak(out), 1.0, accuracy: 0.05, "\(hz) Hz should pass")
            } else {
                XCTAssertLessThan(settledPeak(out), 0.05, "\(hz) Hz should be rejected")
            }
        }
    }

    /// `filtfilt` is forward-backward, so it must not shift the signal in time.
    func testFiltfiltIsZeroPhase() throws {
        let input = tone(500)
        let output = try lowpassFilter(MLXArray(input), cutoff: 4000, fs: fs).asArray(Float.self)
        // Compare mid-signal samples directly: any group delay would show as a
        // phase offset here, and a 500 Hz tone through a 4 kHz filter is
        // otherwise passed untouched.
        for i in stride(from: 12000, to: 24000, by: 997) {
            XCTAssertEqual(output[i], input[i], accuracy: 0.02, "phase shift at sample \(i)")
        }
    }

    // MARK: - Numerical behaviour

    /// The reason the recurrence is in Double.
    ///
    /// A narrow Butterworth puts its poles near z = 1 and amplifies round-off
    /// hard. 187.5 Hz is not a contrived cutoff: `detectBandwidth` returns it for
    /// a full-scale mains hum. The Float32 implementation this replaced measured
    /// about 12 dB from a Double reference here, which is not a filter output.
    func testAccurateAtLowCutoffs() throws {
        var signal = [Float](repeating: 0, count: 96000)
        for i in 0..<signal.count {
            let t = Float(i) / fs
            signal[i] = 0.6 * sin(2 * .pi * 80 * t) + 0.2 * sin(2 * .pi * 160 * t)
                + 0.1 * sin(2 * .pi * 900 * t)
        }

        for cutoff in [187.5 as Float, 375, 562.5, 4875] {
            let (b, a) = try coefficients(cutoff: cutoff, type: "low")
            let actual = try filtfilt(b, a, MLXArray(signal)).asArray(Float.self)
            let expected = referenceFiltfilt(
                b.asArray(Float.self).map(Double.init),
                a.asArray(Float.self).map(Double.init),
                signal.map(Double.init)
            )
            XCTAssertEqual(actual.count, signal.count, "length changed at \(cutoff) Hz")
            XCTAssertGreaterThan(
                snr(expected, actual), 100,
                "filtfilt at \(cutoff) Hz should track a Double reference"
            )
        }
    }

    func testSilenceStaysSilent() throws {
        let out = try lowpassFilter(MLXArray([Float](repeating: 0, count: 48000)),
                                    cutoff: 4000, fs: fs).asArray(Float.self)
        XCTAssertEqual(out.map { abs($0) }.max() ?? 0, 0, accuracy: 1e-12)
    }

    /// DC through a lowpass is preserved; through a highpass it is removed.
    func testDCHandling() throws {
        let dc = [Float](repeating: 0.5, count: 48000)
        let low = try lowpassFilter(MLXArray(dc), cutoff: 4000, fs: fs).asArray(Float.self)
        XCTAssertEqual(low[24000], 0.5, accuracy: 1e-3)

        let high = try highpassFilter(MLXArray(dc), cutoff: 4000, fs: fs).asArray(Float.self)
        XCTAssertEqual(high[24000], 0, accuracy: 1e-3)
    }

    /// High cutoffs are fine up to about 20 kHz at 48 kHz, which covers every
    /// caller in this package.
    func testHighCutoffsAreStable() throws {
        for cutoff in [16000 as Float, 20000] {
            let out = try lowpassFilter(MLXArray(tone(1000)), cutoff: cutoff, fs: fs)
                .asArray(Float.self)
            XCTAssertEqual(settledPeak(out), 1.0, accuracy: 0.05, "gain wrong at \(cutoff) Hz")
            XCTAssertFalse(out.contains { !$0.isFinite }, "non-finite at \(cutoff) Hz")
        }
    }

    /// A cutoff approaching Nyquist is currently unusable, and this pins that.
    ///
    /// Pre-existing, not a consequence of moving the recurrence to Double: the
    /// Metal Float32 implementation produces the identical all-NaN result at
    /// 23900 Hz. The cause is upstream of the recurrence, in `butterworth`. A
    /// lowpass approaching Nyquist puts its poles onto z = -1 and the Float32
    /// design loses the margin. Measuring that margin as `a(-1)` at 48 kHz:
    /// 3.76 at 8 kHz, 4.1e-02 at 20 kHz, 3.4e-03 at 22 kHz, 6.6e-07 at
    /// 23812.5 Hz, and -2.4e-07 at 23900 Hz - where it has crossed, the pole sits
    /// outside the unit circle, and the filter diverges.
    ///
    /// What degrades first is not the passband, which holds 1.000 until the very
    /// top, but `filtfilt`'s edge transient: 2.5x at 22 kHz, 53x at 23 kHz, 415x
    /// at 23.5 kHz, 9636x at 23812.5 Hz.
    ///
    /// Fixing it means designing the coefficients in Double, which changes the
    /// numbers every caller gets and diverges from the MLX Python reference that
    /// carries the same Float32 design. That is a separate decision, so this
    /// records the limitation rather than asserting it away. If someone fixes it
    /// this test fails, which is the point: delete it and update the note on
    /// ``lowpassFilter``.
    func testNearNyquistCutoffIsKnownBroken() throws {
        let input = tone(1000)
        let out = try lowpassFilter(MLXArray(input), cutoff: 23812.5, fs: fs).asArray(Float.self)

        // Passband is still intact this close in.
        XCTAssertEqual(settledPeak(out), 1.0, accuracy: 0.25)

        // The edges are not.
        let margin = 4800
        var edge: Float = 0
        for (i, v) in out.enumerated() where i < margin || i >= out.count - margin {
            if v.isFinite { edge = max(edge, abs(v)) }
        }
        XCTAssertGreaterThan(
            edge, 100,
            "23812.5 Hz used to ring up to ~9636 at the edges; if it no longer does, the limitation is fixed"
        )

        let diverges = try lowpassFilter(MLXArray(input), cutoff: 23900, fs: fs).asArray(Float.self)
        XCTAssertTrue(
            diverges.contains { !$0.isFinite },
            "23900 Hz used to diverge to NaN; if it no longer does, the limitation is fixed"
        )
    }

    func testShortSignalThrows() throws {
        let (b, a) = try coefficients(cutoff: 4000, type: "low")
        XCTAssertThrowsError(try filtfilt(b, a, MLXArray([Float](repeating: 0, count: 1))))
    }

    /// Lengths that do not divide anything convenient, including ones below the
    /// old 1000-sample threshold that used to select a different backend.
    func testAwkwardLengths() throws {
        let (b, a) = try coefficients(cutoff: 4000, type: "low")
        for count in [31, 100, 999, 1001, 4097, 65537] {
            let input = tone(500, count: count)
            let out = try filtfilt(b, a, MLXArray(input)).asArray(Float.self)
            XCTAssertEqual(out.count, count, "length changed for \(count) samples")
            XCTAssertFalse(out.contains { $0.isNaN }, "NaN for \(count) samples")
        }
    }

    /// `lfilter` is one-directional and stateful; running it in two halves with
    /// the returned state must equal running it whole.
    func testLfilterStateIsResumable() throws {
        let (b, a) = try coefficients(cutoff: 4000, type: "low")
        let input = tone(700, count: 20000)

        let (whole, _) = lfilter(b, a, MLXArray(input))
        let wholeValues = whole.asArray(Float.self)

        let (first, state) = lfilter(b, a, MLXArray(Array(input[0..<8000])))
        let (second, _) = lfilter(b, a, MLXArray(Array(input[8000...])), zi: state)
        let resumed = first.asArray(Float.self) + second.asArray(Float.self)

        XCTAssertEqual(resumed.count, wholeValues.count)
        for i in stride(from: 0, to: wholeValues.count, by: 613) {
            XCTAssertEqual(resumed[i], wholeValues[i], accuracy: 1e-5, "mismatch at \(i)")
        }
    }
}
