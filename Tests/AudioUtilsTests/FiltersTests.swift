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

        // Deliberately the same fabricated zi the implementation uses, not the
        // true steady state. This test is about whether the recurrence carries
        // its precision; which zi is correct is a separate question, recorded in
        // testNearNyquistStartupTransientIsKnown.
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

    /// Cutoffs approaching Nyquist, which used to diverge to NaN.
    ///
    /// Every pole converges on z = -1 as the cutoff approaches Nyquist, so
    /// `a(-1)` - a product of four tiny numbers - had to be reached by an
    /// alternating sum of coefficients of order one to six. In Float32 there was
    /// no significance left in the result and its sign became arbitrary: at
    /// 23900 Hz the pole landed at radius 1.012, outside the unit circle, and the
    /// output was entirely NaN. Designing in Double, and keeping Double all the
    /// way to the recurrence, holds every pole inside and the passband flat.
    func testNearNyquistCutoffsAreStable() throws {
        for cutoff in [22000 as Float, 23000, 23500, 23812.5, 23900, 23976] {
            let out = try lowpassFilter(MLXArray(tone(1000)), cutoff: cutoff, fs: fs)
                .asArray(Float.self)
            XCTAssertFalse(out.contains { !$0.isFinite }, "non-finite at \(cutoff) Hz")
            // A 1 kHz tone is deep in the passband of all of these. Above
            // 23900 Hz the startup transient below outlasts the settling window,
            // so the passband is only measurable up to there.
            if cutoff <= 23900 {
                XCTAssertEqual(settledPeak(out), 1.0, accuracy: 0.05, "gain wrong at \(cutoff) Hz")
            }
        }
    }

    /// What the design fix does *not* fix: the startup transient near Nyquist.
    ///
    /// `lfilterZiDouble` is not scipy's `lfilter_zi`. It is a fabricated
    /// approximation - DC gain spread linearly across the state - carried over
    /// from the MLX Python reference, whose own comment said "this approximation
    /// works well". It does for well-damped filters, where the mismatch decays in
    /// a few samples. It does not when the poles sit near the unit circle: the
    /// filter starts far from steady state and rings. Measured on a unit tone at
    /// 48 kHz, peak excursion at the edges: 2.5x at 22 kHz, 53x at 23 kHz, 415x
    /// at 23.5 kHz, 7824x at 23812.5 Hz, 51513x at 23900 Hz. The passband and the
    /// stability are fine throughout - this is the edges only.
    ///
    /// Solving `(I - A^T) zi = B` properly removes all of it, and was measured to
    /// do so. It is not applied because it changes the output at every cutoff,
    /// not just these, and moves SR parity against the MLX Python reference from
    /// 108.4 dB to 96.4 dB - the reference carries the same approximation, so
    /// correcting it here is a deliberate divergence rather than a fix that both
    /// sides share. That is a decision about which reference to honour, not a
    /// numerical question, so this records the state instead of choosing.
    ///
    /// Not reachable through `bandwidthSub`: it passes through untouched once the
    /// detected edge is within 100 Hz of Nyquist, and its input is band-limited
    /// well below that anyway.
    func testNearNyquistStartupTransientIsKnown() throws {
        let out = try lowpassFilter(MLXArray(tone(1000)), cutoff: 23812.5, fs: fs)
            .asArray(Float.self)
        XCTAssertEqual(settledPeak(out), 1.0, accuracy: 0.05, "passband should be intact")

        let margin = 4800
        var edge: Float = 0
        for (i, v) in out.enumerated() where i < margin || i >= out.count - margin {
            if v.isFinite { edge = max(edge, abs(v)) }
        }
        XCTAssertGreaterThan(
            edge, 100,
            "if this no longer rings, lfilterZiDouble was corrected - delete this test"
        )
    }

    /// The design itself, against the exact bilinear-transformed Butterworth
    /// magnitude - an oracle in closed form, independent of any implementation:
    ///
    ///     |H(w)| = 1 / sqrt(1 + (tan(w/2) / tan(wc/2))^(2N))
    ///
    /// The Float32 design was wrong by 2.8 dB (lowpass) and 29.4 dB (highpass) at
    /// 187.5 Hz, and by 21.7 dB (lowpass) at 23 kHz. `bandwidthSub` highpasses at
    /// exactly the low end of that range, so this was not a corner case.
    func testDesignMatchesTheExactResponse() throws {
        func response(_ b: [Double], _ a: [Double], _ omega: Double) -> Double {
            func evaluate(_ c: [Double]) -> (Double, Double) {
                var re = 0.0, im = 0.0
                for (k, v) in c.enumerated() {
                    re += v * cos(-omega * Double(k))
                    im += v * sin(-omega * Double(k))
                }
                return (re, im)
            }
            let (nr, ni) = evaluate(b)
            let (dr, di) = evaluate(a)
            return ((nr * nr + ni * ni) / (dr * dr + di * di)).squareRoot()
        }

        let order = 4
        for cutoff in [187.5, 375.0, 562.5, 1000.0, 4875.0, 12000.0,
                       20000.0, 22000.0, 23000.0, 23500.0, 23812.5, 23900.0] {
            let wn = cutoff / (Double(fs) / 2)
            for type in ["low", "high"] {
                let (b, a) = try butterworthCoefficients(order: order, wn: wn, filterType: type)
                var worst = 0.0
                for i in 1..<400 {
                    let omega = Double.pi * Double(i) / 400.0
                    let ratio = type == "low"
                        ? tan(omega / 2) / tan(Double.pi * wn / 2)
                        : tan(Double.pi * wn / 2) / tan(omega / 2)
                    let expected = 1.0 / (1.0 + pow(ratio, Double(2 * order))).squareRoot()
                    guard expected > 1e-4 else { continue }   // ignore deep stopband
                    worst = max(worst, abs(20 * log10(response(b, a, omega) / expected)))
                }
                XCTAssertLessThan(
                    worst, 0.01,
                    "\(type)pass at \(cutoff) Hz is \(worst) dB from the exact response"
                )
            }
        }
    }

    /// Every pole strictly inside the unit circle, across the range. This is the
    /// property that actually failed - at 23900 Hz the Float32 design produced a
    /// pole at radius 1.012, and an unstable filter cannot be rescued downstream.
    func testAllPolesAreInsideTheUnitCircle() throws {
        for cutoff in [187.5, 1000.0, 12000.0, 23000.0, 23900.0, 23976.0] {
            let wn = cutoff / (Double(fs) / 2)
            for type in ["low", "high"] {
                let (_, a) = try butterworthCoefficients(order: 4, wn: wn, filterType: type)
                // |poles| via the product of the roots: for a monic denominator
                // that is the constant term, so every root is inside when it is
                // below 1 and the polynomial has no sign change at +-1.
                XCTAssertLessThan(
                    abs(a[a.count - 1]), 1.0,
                    "\(type)pass at \(cutoff) Hz: |product of poles| >= 1"
                )
                let atPlusOne = a.reduce(0, +)
                var atMinusOne = 0.0
                for (i, v) in a.enumerated() { atMinusOne += (i % 2 == 0) ? v : -v }
                XCTAssertGreaterThan(atPlusOne, 0, "\(type)pass at \(cutoff) Hz: a(1) <= 0")
                XCTAssertGreaterThan(atMinusOne, 0, "\(type)pass at \(cutoff) Hz: a(-1) <= 0")
            }
        }
    }

    /// Orders other than 4, which take the general branch of the recurrence
    /// rather than the unrolled one, and a different pole count in the design.
    /// Every caller in this package designs order 4, so nothing else covered
    /// these.
    func testOtherFilterOrders() throws {
        for order in [1, 2, 3, 5, 6, 8] {
            let passed = try lowpassFilter(MLXArray(tone(500)), cutoff: 4000, fs: fs, order: order)
                .asArray(Float.self)
            XCTAssertFalse(passed.contains { !$0.isFinite }, "lowpass order \(order) non-finite")
            // Order 1 rolls off slowly enough to lose 0.15 dB at 500 Hz.
            XCTAssertEqual(
                settledPeak(passed), 1.0, accuracy: order == 1 ? 0.02 : 0.001,
                "lowpass order \(order) passband"
            )

            let rejected = try highpassFilter(MLXArray(tone(500)), cutoff: 4000, fs: fs, order: order)
                .asArray(Float.self)
            XCTAssertFalse(rejected.contains { !$0.isFinite }, "highpass order \(order) non-finite")
            XCTAssertLessThan(
                settledPeak(rejected), order == 1 ? 0.05 : 0.01,
                "highpass order \(order) should reject 500 Hz"
            )
        }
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
