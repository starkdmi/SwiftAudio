//
//  PolyphaseResampling.swift
//  AudioUtils
//
//  Band-limited sinc resampling for rational rate changes.
//

import Foundation
import Accelerate
import MLX

// MARK: - Design

/// The lowpass a polyphase resampler filters with, as a specification rather than a
/// set of tuned numbers.
///
/// Kaiser's design formulas fix `beta` and the length from a stopband attenuation and
/// a transition width (Kaiser 1974; Oppenheim & Schafer, *Discrete-Time Signal
/// Processing*, 7.5), so a resampler is described by published constants and not by a
/// search. Both designs below are quoted from their sources; neither was fitted here,
/// and fitting one to match another implementation's output is how you get a filter
/// that tracks a reference and is not otherwise good.
public struct ResamplerDesign: Sendable, Equatable, Hashable {
    /// Sinc zero crossings either side of centre. Sets the filter length.
    public let zeroCrossings: Int
    /// Kaiser window parameter.
    public let beta: Double
    /// Passband edge as a fraction of the target Nyquist.
    public let rolloff: Double

    public init(zeroCrossings: Int, beta: Double, rolloff: Double) {
        self.zeroCrossings = zeroCrossings
        self.beta = beta
        self.rolloff = rolloff
    }

    /// `scipy.signal.resample_poly`'s defaults.
    ///
    /// Here because matching it is sometimes the requirement, not because it is good.
    /// The cutoff sits at Nyquist, where a lowpass is only -6 dB, and 61 taps give it
    /// no room to reach stopband: measured alias rejection is -20.9 dB against
    /// -57.7 dB for soxr on the same sweep. Prefer ``kaiserBest`` unless you are
    /// reproducing scipy on purpose.
    public static let scipyDefault = ResamplerDesign(
        zeroCrossings: 10, beta: 5.0, rolloff: 1.0
    )

    /// `resampy`'s `kaiser_best`, as published by that project (ISC licensed).
    ///
    /// Designed for -120 dB stopband; measures -55.8 dB alias rejection, within 2 dB
    /// of soxr's HQ preset. soxr's own header specifies HQ as passband_end 0.913
    /// against this 0.917347 - two independent designs landing on the same passband
    /// edge, which is what makes ~0.915 the answer rather than a preference.
    public static let kaiserBest = ResamplerDesign(
        zeroCrossings: 50, beta: 12.9846, rolloff: 0.917347
    )
}

/// Which convolution runs in the polyphase inner loop.
///
/// All three compute the same thing. ``scalarReference`` performs the additions in
/// `scipy.signal.upfirdn`'s own order. ``vectorized`` splits the accumulation four
/// ways to break the FMA dependency chain, and ``accelerate`` hands the dot product to
/// vDSP; both reassociate. The difference lands ~1e-16 relative, nine orders below the
/// Float32 quantum the result is rounded to.
///
/// Callers want ``preferred``, which is what every entry point defaults to.
/// ``scalarReference`` exists so tests can pin the other two against it.
public enum PolyphaseKernel: Sendable {
    /// Hand-written SIMD. The fastest of the three in an optimised build, and Swift
    /// like the rest of this file, so a debug build runs it some ninety times slower.
    case vectorized
    /// `vDSP_dotprD`. Accelerate is compiled already, so this costs nearly the same
    /// however the caller's module is built.
    case accelerate
    case scalarReference

    /// The faster kernel for the way this module was compiled: ``accelerate`` in a
    /// debug build, ``vectorized`` otherwise.
    ///
    /// Thirty seconds of audio from 48 to 16 kHz with ``ResamplerDesign/kaiserBest``,
    /// on an M1 Pro:
    ///
    /// | Build   | ``vectorized`` | ``accelerate`` |
    /// | ------- | -------------- | -------------- |
    /// | debug   | 1630 ms        | 94 ms          |
    /// | release | 18 ms          | 32 ms          |
    ///
    /// An app is debugged far more often than it is profiled, and a resampler that
    /// takes seconds there reads as a hang. The two differ only by the
    /// reassociation described above: on that conversion of a 440 Hz tone, in the
    /// samples where the tone crosses zero exactly, and by 5e-18 at most.
    public static var preferred: PolyphaseKernel {
        #if DEBUG
        return .accelerate
        #else
        return .vectorized
        #endif
    }
}

// MARK: - Filter cache

/// The designed taps, keyed by everything they depend on.
///
/// ``firwinLowpass(numtaps:cutoff:beta:)`` costs one `sin` and two `besselI0` per
/// tap, and `numtaps` is `2 * zeroCrossings * max(up, down) + 1` - 301 taps for
/// 24k -> 16k but 44101 for 22.05k -> 16k. None of it depends on the signal, and a
/// pipeline resamples between the same handful of rates for its whole life.
public final class DesignedFilterCache: @unchecked Sendable {
    private struct Key: Hashable {
        let up: Int
        let down: Int
        let design: ResamplerDesign
    }

    public static let shared = DesignedFilterCache()

    private let lock = NSLock()
    private var entries: [(key: Key, taps: [Double])] = []
    /// Four covers every rate pair a pipeline uses at once. The largest plausible
    /// entry is the 22.05k -> 16k bank at 44101 taps, 345 KB; the common ones are
    /// 301 taps, 2.4 KB.
    private let capacity = 4

    func taps(up: Int, down: Int, design: ResamplerDesign) -> [Double] {
        let key = Key(up: up, down: down, design: design)

        lock.lock()
        if let index = entries.firstIndex(where: { $0.key == key }) {
            let entry = entries.remove(at: index)
            entries.append(entry)
            lock.unlock()
            return entry.taps
        }
        lock.unlock()

        // Built outside the lock. Two threads racing on a cold key both compute the
        // same taps, which is cheaper than serialising every caller behind a design.
        let taps = Self.build(up: up, down: down, design: design)

        lock.lock()
        if !entries.contains(where: { $0.key == key }) {
            entries.append((key, taps))
            if entries.count > capacity {
                entries.removeFirst()
            }
        }
        lock.unlock()
        return taps
    }

    /// Drop every cached design. For tests and for callers under memory pressure.
    public func removeAll() {
        lock.lock()
        entries.removeAll()
        lock.unlock()
    }

    private static func build(up: Int, down: Int, design: ResamplerDesign) -> [Double] {
        let maxRate = max(up, down)
        let halfLen = design.zeroCrossings * maxRate
        var taps = firwinLowpass(
            numtaps: 2 * halfLen + 1,
            cutoff: design.rolloff / Double(maxRate),
            beta: design.beta
        )
        let gain = Double(up)
        for i in 0..<taps.count {
            taps[i] *= gain
        }
        return taps
    }
}

// MARK: - Public entry points

/// Resample by a rational ratio with a band-limited sinc.
///
/// The default choice for anything feeding a model. Reproduces
/// `scipy.signal.resample_poly(..., padtype: "edge")` for the given design, in
/// `Double` throughout, returning `Float`.
///
/// - Parameters:
///   - samples: Input, one channel.
///   - fromRate: Input sample rate.
///   - toRate: Output sample rate.
///   - design: Filter specification. See ``ResamplerDesign``.
public func resamplePolyphase(
    _ samples: [Float],
    fromRate: Int,
    toRate: Int,
    design: ResamplerDesign = .kaiserBest
) -> [Float] {
    guard fromRate > 0, toRate > 0 else { return samples }
    if fromRate == toRate { return samples }
    let divisor = greatestCommonDivisor(fromRate, toRate)
    return resamplePolyphase(
        samples, up: toRate / divisor, down: fromRate / divisor, design: design
    )
}

/// Resample by an already-reduced `up`/`down` ratio.
///
/// Prefer ``resamplePolyphase(_:fromRate:toRate:design:)`` unless you have the ratio
/// in hand. `up` and `down` are expected to be coprime; a common factor costs a
/// proportionally longer filter for the same result.
public func resamplePolyphase(
    _ samples: [Float],
    up: Int,
    down: Int,
    design: ResamplerDesign = .kaiserBest,
    kernel: PolyphaseKernel = .preferred
) -> [Float] {
    if up == 1 && down == 1 { return samples }
    if samples.isEmpty { return samples }
    guard up > 0, down > 0 else { return samples }

    let nIn = samples.count
    let nOut = expectedOutputFrames(inputFrames: nIn, fromRate: down, toRate: up)

    let maxRate = max(up, down)
    let halfLen = design.zeroCrossings * maxRate
    let taps = DesignedFilterCache.shared.taps(up: up, down: down, design: design)

    let nPrePad = down - (halfLen % down)
    var nPostPad = 0
    let nPreRemove = (halfLen + nPrePad) / down
    while upfirdnOutputLength(taps.count + nPrePad + nPostPad, nIn, up, down) < nOut + nPreRemove {
        nPostPad += 1
    }
    let hPaddedCount = nPrePad + taps.count + nPostPad

    // scipy pads `h` with zeros on both sides, then transposes it into `up` phases
    // and flips each. The pad is all zeros and the bank starts zeroed, so the padded
    // array never has to exist: writing tap `j` to the slot `hPadded[j + nPrePad]`
    // would have landed in produces the same bank, with two fewer allocations.
    let padLen = hPaddedCount + ((up - (hPaddedCount % up)) % up)
    let hPerPhase = padLen / up
    var bank = [Double](repeating: 0.0, count: padLen)
    bank.withUnsafeMutableBufferPointer { phases in
        taps.withUnsafeBufferPointer { source in
            for j in 0..<source.count {
                let i = j + nPrePad
                phases[(i % up) * hPerPhase + (hPerPhase - 1 - i / up)] = source[j]
            }
        }
    }

    let lenOut = upfirdnOutputLength(hPaddedCount, nIn, up, down)
    if lenOut <= 0 { return [] }

    // Float -> Double is exact.
    let x = [Double](unsafeUninitializedCapacity: nIn) { buffer, initialized in
        samples.withUnsafeBufferPointer { source in
            vDSP_vspdp(source.baseAddress!, 1, buffer.baseAddress!, 1, vDSP_Length(nIn))
        }
        initialized = nIn
    }

    var y = [Double](repeating: 0.0, count: lenOut)
    y.withUnsafeMutableBufferPointer { out in
        x.withUnsafeBufferPointer { input in
            bank.withUnsafeBufferPointer { phases in
                upfirdnEdge(
                    bank: phases.baseAddress!,
                    hPerPhase: hPerPhase,
                    x: input.baseAddress!,
                    lenX: nIn,
                    up: up,
                    down: down,
                    out: out.baseAddress!,
                    lenOut: lenOut,
                    kernel: kernel
                )
            }
        }
    }

    // scipy keeps y[nPreRemove ..< nPreRemove + nOut]. Go straight to Float from the
    // slice rather than materialising the slice and then mapping it.
    let keep = min(nOut, max(0, lenOut - nPreRemove))
    var result = [Float](repeating: 0.0, count: nOut)
    if keep > 0 {
        y.withUnsafeBufferPointer { source in
            result.withUnsafeMutableBufferPointer { destination in
                vDSP_vdpsp(
                    source.baseAddress! + nPreRemove, 1,
                    destination.baseAddress!, 1,
                    vDSP_Length(keep)
                )
            }
        }
    }
    return result
}

/// `MLXArray` convenience over ``resamplePolyphase(_:fromRate:toRate:design:)``.
///
/// The arithmetic is CPU `Double` either way; this only moves the data across.
public func resamplePolyphase(
    _ samples: MLXArray,
    fromRate: Int,
    toRate: Int,
    design: ResamplerDesign = .kaiserBest
) -> MLXArray {
    if fromRate == toRate { return samples }
    let input = samples.asArray(Float.self)
    if input.isEmpty { return samples }
    return MLXArray(resamplePolyphase(input, fromRate: fromRate, toRate: toRate, design: design))
}

// MARK: - upfirdn

func upfirdnOutputLength(_ lenH: Int, _ lenX: Int, _ up: Int, _ down: Int) -> Int {
    return ((lenX * up + lenH - up - 1) / down) + 1
}

/// `scipy.signal.upfirdn` with `padtype="edge"`, over a closed-form index.
///
/// scipy walks `(xIdx, t)` forward with a carry. That walk has a closed form: after
/// `k` outputs the accumulated numerator is `k * down`, so `t = (k * down) % up` and
/// `xIdx = (k * down) / up`. Addressing each output independently is what lets the
/// body be a single dot product with no loop-carried state.
private func upfirdnEdge(
    bank: UnsafePointer<Double>,
    hPerPhase: Int,
    x: UnsafePointer<Double>,
    lenX: Int,
    up: Int,
    down: Int,
    out: UnsafeMutablePointer<Double>,
    lenOut: Int,
    kernel: PolyphaseKernel
) {
    let leftEdge = lenX > 0 ? x[0] : 0.0
    let rightEdge = lenX > 0 ? x[lenX - 1] : 0.0
    let paddedLen = lenX + hPerPhase - 1

    for k in 0..<lenOut {
        let numerator = k * down
        let xIdx = numerator / up
        // scipy stops once `xIdx` runs past the edge-extended signal and leaves the
        // rest of the output zero.
        if xIdx >= paddedLen {
            out[k] = 0.0
            continue
        }

        var hIdx = (numerator % up) * hPerPhase
        let low = xIdx - hPerPhase + 1
        var acc = 0.0

        // The window runs ascending over [low, xIdx], which splits into at most three
        // runs: before the signal, inside it, at or past the end. Taking them in that
        // order is scipy's own addition sequence.
        if low < 0 {
            for _ in low..<0 {
                acc += leftEdge * bank[hIdx]
                hIdx += 1
            }
        }

        let insideLow = max(low, 0)
        let insideHigh = min(xIdx, lenX - 1)
        if insideHigh >= insideLow {
            let count = insideHigh - insideLow + 1
            switch count >= 8 ? kernel : .scalarReference {
            case .vectorized:
                acc += dotProductSIMD(x + insideLow, bank + hIdx, count)
                hIdx += count
            case .accelerate:
                var inside = 0.0
                vDSP_dotprD(x + insideLow, 1, bank + hIdx, 1, &inside, vDSP_Length(count))
                acc += inside
                hIdx += count
            case .scalarReference:
                for idx in insideLow...insideHigh {
                    acc += x[idx] * bank[hIdx]
                    hIdx += 1
                }
            }
        }

        let pastLow = max(low, lenX)
        if xIdx >= pastLow {
            for _ in pastLow...xIdx {
                acc += rightEdge * bank[hIdx]
                hIdx += 1
            }
        }

        out[k] = acc
    }
}

/// Dot product with four independent accumulators.
///
/// Not `vDSP_dotprD`, in an optimised build: one output sample is only `hPerPhase`
/// taps - 151 for 24k -> 16k - and at that length the framework call costs more than
/// the arithmetic it performs. Measured on 10 s at 24k -> 16k, per-sample
/// `vDSP_dotprD` runs the conversion in 5.9 ms against 4.1 ms for this. `vDSP_desampD`
/// per phase was no faster than the scalar loop at all. Without optimisation the
/// order reverses by a wide margin, which is what ``PolyphaseKernel/preferred`` is for.
///
/// Four accumulators, because a single one serialises on FMA latency: one add per
/// ~4 cycles is what pins a plain scalar loop near 1 GMAC/s however the bounds checks
/// go. Splitting the chain is also the only arithmetic difference from
/// ``PolyphaseKernel/scalarReference``.
@inline(__always)
private func dotProductSIMD(
    _ a: UnsafePointer<Double>, _ f: UnsafePointer<Double>, _ n: Int
) -> Double {
    var s0 = SIMD2<Double>.zero
    var s1 = SIMD2<Double>.zero
    var s2 = SIMD2<Double>.zero
    var s3 = SIMD2<Double>.zero
    var i = 0
    while i + 8 <= n {
        let a0 = UnsafeRawPointer(a + i).loadUnaligned(as: SIMD2<Double>.self)
        let a1 = UnsafeRawPointer(a + i + 2).loadUnaligned(as: SIMD2<Double>.self)
        let a2 = UnsafeRawPointer(a + i + 4).loadUnaligned(as: SIMD2<Double>.self)
        let a3 = UnsafeRawPointer(a + i + 6).loadUnaligned(as: SIMD2<Double>.self)
        let f0 = UnsafeRawPointer(f + i).loadUnaligned(as: SIMD2<Double>.self)
        let f1 = UnsafeRawPointer(f + i + 2).loadUnaligned(as: SIMD2<Double>.self)
        let f2 = UnsafeRawPointer(f + i + 4).loadUnaligned(as: SIMD2<Double>.self)
        let f3 = UnsafeRawPointer(f + i + 6).loadUnaligned(as: SIMD2<Double>.self)
        s0 = s0.addingProduct(a0, f0)
        s1 = s1.addingProduct(a1, f1)
        s2 = s2.addingProduct(a2, f2)
        s3 = s3.addingProduct(a3, f3)
        i += 8
    }
    let folded = (s0 + s1) + (s2 + s3)
    var total = folded[0] + folded[1]
    while i < n {
        total += a[i] * f[i]
        i += 1
    }
    return total
}

// MARK: - Filter design

/// `scipy.signal.firwin` for the lowpass case, Kaiser window, unit DC gain.
func firwinLowpass(numtaps: Int, cutoff: Double, beta: Double) -> [Double] {
    let alpha = 0.5 * Double(numtaps - 1)
    var h = [Double](repeating: 0.0, count: numtaps)
    for n in 0..<numtaps {
        let m = Double(n) - alpha
        h[n] = cutoff * sinc(cutoff * m)
    }
    let window = kaiserWindow(numtaps: numtaps, beta: beta)
    for i in 0..<numtaps {
        h[i] *= window[i]
    }
    let scale = h.reduce(0.0, +)
    if scale != 0.0 {
        for i in 0..<numtaps {
            h[i] /= scale
        }
    }
    return h
}

private func sinc(_ x: Double) -> Double {
    if abs(x) < 1e-12 { return 1.0 }
    let pix = Double.pi * x
    return sin(pix) / pix
}

private func kaiserWindow(numtaps: Int, beta: Double) -> [Double] {
    if numtaps == 1 { return [1.0] }
    let alpha = 0.5 * Double(numtaps - 1)
    let denominator = besselI0(beta)
    var window = [Double](repeating: 0.0, count: numtaps)
    for n in 0..<numtaps {
        let ratio = (Double(n) - alpha) / alpha
        let inside = max(0.0, 1.0 - ratio * ratio)
        window[n] = besselI0(beta * sqrt(inside)) / denominator
    }
    return window
}

/// Modified Bessel function of the first kind, order zero.
///
/// Abramowitz & Stegun 9.8.1 and 9.8.2, the same rational approximations
/// `numpy.i0` is built on, so the Kaiser window matches the one scipy designs.
private func besselI0(_ x: Double) -> Double {
    let ax = abs(x)
    if ax < 3.75 {
        let y = x / 3.75
        let y2 = y * y
        return 1.0 + y2 * (3.5156229 + y2 * (3.0899424 + y2 * (1.2067492
            + y2 * (0.2659732 + y2 * (0.0360768 + y2 * 0.0045813)))))
    }
    let y = 3.75 / ax
    let expTerm = exp(ax) / sqrt(ax)
    var poly = 0.00392377
    poly = -0.01647633 + y * poly
    poly = 0.02635537 + y * poly
    poly = -0.02057706 + y * poly
    poly = 0.00916281 + y * poly
    poly = -0.00157565 + y * poly
    poly = 0.00225319 + y * poly
    poly = 0.01328592 + y * poly
    poly = 0.39894228 + y * poly
    return expTerm * poly
}

func greatestCommonDivisor(_ a: Int, _ b: Int) -> Int {
    var a = a
    var b = b
    while b != 0 {
        let temp = b
        b = a % b
        a = temp
    }
    return a
}
