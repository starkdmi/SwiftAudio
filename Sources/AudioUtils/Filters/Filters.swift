//
//  Filters.swift
//  AudioUtils
//
//  Butterworth design, and zero-phase IIR filtering.
//
//  Filter *design* is small array work and stays on the GPU. Filter
//  *application* is a serial recurrence and runs on the CPU in Double - see
//  `lfilterDouble` for the measurements behind that.
//

import MLX
import Foundation

// MARK: - Error Types

public enum FiltersError: Error {
    case unsupportedFilterType(String)
    case signalTooShort
    case invalidSamplingFrequency
}

// MARK: - Filter Design

/// Butterworth coefficients, designed in `Double`.
///
/// The design is ill-conditioned as a polynomial, at both ends of the range.
/// Every pole converges on z = -1 as the cutoff approaches Nyquist and on z = +1
/// as it approaches DC, so the quantity that decides stability - `a(-1)` or
/// `a(1)`, a product of four tiny numbers - has to be reached by an alternating
/// sum of coefficients of order one to six. That is catastrophic cancellation:
/// in Float32 there is no significance left in the answer, and its sign becomes
/// arbitrary.
///
/// Measured against the exact bilinear-transformed Butterworth magnitude,
/// `1 / sqrt(1 + (tan(w/2)/tan(wc/2))^(2N))`, at order 4 and 48 kHz, the Float32
/// design was wrong by 2.8 dB (lowpass) and 29.4 dB (highpass) at a 187.5 Hz
/// cutoff, 21.7 dB (lowpass) at 23 kHz, and by 23900 Hz it had pushed a pole to
/// radius 1.012 - outside the unit circle, so the filter diverged to NaN. This
/// version measures 0.000 dB across that whole sweep and keeps every pole inside.
///
/// The precision has to survive all the way to the recurrence. Rounding these
/// coefficients back to Float32 for storage re-creates the cancellation and
/// undoes the fix - measured, the 187.5 Hz highpass goes from 0.000 dB back to
/// 35.9 dB. That is why ``lowpassFilter`` and ``highpassFilter`` keep Double
/// from design through to output, and why ``butterworth`` below cannot be exact
/// near the extremes however carefully it is computed.
func butterworthCoefficients(
    order: Int,
    wn: Double,
    filterType: String
) throws -> (b: [Double], a: [Double]) {
    guard filterType == "low" || filterType == "high" else {
        throw FiltersError.unsupportedFilterType(filterType)
    }
    let highpass = filterType == "high"

    // Analog prototype poles on the unit circle, prewarped, then bilinear
    // transformed: z = (2*fs + s) / (2*fs - s) with fs = 2.
    var polesRe = [Double](repeating: 0, count: order)
    var polesIm = [Double](repeating: 0, count: order)
    let warped = 4.0 * tan(Double.pi * wn / 2.0)

    for k in 1...order {
        let theta = Double.pi * (2.0 * Double(k) - 1.0) / (2.0 * Double(order))
        var re = -sin(theta)
        var im = -cos(theta)
        if highpass {
            let d = re * re + im * im
            re = warped * re / d
            im = -warped * im / d
        } else {
            re *= warped
            im *= warped
        }
        let nr = 4.0 + re, ni = im
        let dr = 4.0 - re, di = -im
        let dd = dr * dr + di * di
        polesRe[k - 1] = (nr * dr + ni * di) / dd
        polesIm[k - 1] = (ni * dr - nr * di) / dd
    }

    // Numerator: (z - zero)^order, with the zero real at -1 or +1.
    var b = [Double](repeating: 0, count: order + 1)
    let zero: Double = highpass ? 1 : -1
    b[0] = 1
    for i in 0..<order {
        var next = [Double](repeating: 0, count: order + 1)
        for j in 0...i {
            next[j] += b[j]
            next[j + 1] += -zero * b[j]
        }
        b = next
    }

    // Denominator: complex product of (z - pole). The imaginary part cancels,
    // the poles being conjugate pairs.
    var aRe = [Double](repeating: 0, count: order + 1)
    var aIm = [Double](repeating: 0, count: order + 1)
    aRe[0] = 1
    for k in 0..<order {
        var nRe = [Double](repeating: 0, count: order + 1)
        var nIm = [Double](repeating: 0, count: order + 1)
        for j in 0...k {
            nRe[j] += aRe[j]
            nIm[j] += aIm[j]
            nRe[j + 1] += -(aRe[j] * polesRe[k] - aIm[j] * polesIm[k])
            nIm[j + 1] += -(aRe[j] * polesIm[k] + aIm[j] * polesRe[k])
        }
        aRe = nRe; aIm = nIm
    }
    let a = aRe

    // Unity gain at DC for a lowpass, at Nyquist for a highpass.
    let gain: Double
    if highpass {
        var bSum = 0.0, aSum = 0.0
        for (i, v) in b.enumerated() { bSum += (i % 2 == 0) ? v : -v }
        for (i, v) in a.enumerated() { aSum += (i % 2 == 0) ? v : -v }
        gain = aSum / bSum
    } else {
        gain = a.reduce(0, +) / b.reduce(0, +)
    }
    b = b.map { $0 * gain }

    let a0 = a[0]
    return (b.map { $0 / a0 }, a.map { $0 / a0 })
}

/// Design a Butterworth filter
///
/// - Parameters:
///   - order: Filter order
///   - cutoff: Normalized cutoff frequency (0 to 1)
///   - filterType: Filter type ("low" or "high")
///   - fs: Sampling frequency (optional, for denormalized cutoff)
/// - Returns: Tuple of (b, a) filter coefficients
/// - Important: The coefficients come back as Float32, which cannot represent
///   this design near DC or near Nyquist - see ``butterworthCoefficients`` for
///   why. Within roughly 0.02 to 0.9 of Nyquist that loss is immaterial; outside
///   it, prefer ``lowpassFilter`` or ``highpassFilter``, which keep the design in
///   Double all the way through the filtering and are accurate across the range.
public func butterworth(
    order: Int,
    cutoff: Float,
    filterType: String = "low",
    fs: Float? = nil
) throws -> (b: MLXArray, a: MLXArray) {
    let wn: Float
    if let fs = fs {
        guard fs > 0 else {
            throw FiltersError.invalidSamplingFrequency
        }
        wn = cutoff / (fs / 2.0)
    } else {
        wn = cutoff
    }

    let (b, a) = try butterworthCoefficients(
        order: order, wn: Double(wn), filterType: filterType
    )
    return (MLXArray(b.map { Float($0) }), MLXArray(a.map { Float($0) }))
}

// MARK: - Filter Application

/// Apply a digital filter forward and backward (zero-phase filtering)
///
/// - Parameters:
///   - b: Numerator coefficients
///   - a: Denominator coefficients
///   - signal: Input signal
/// - Returns: Filtered signal
public func filtfilt(_ b: MLXArray, _ a: MLXArray, _ signal: MLXArray) throws -> MLXArray {
    let nfilt = max(a.shape[0], b.shape[0])
    var bVals = b.asArray(Float.self).map(Double.init)
    var aVals = a.asArray(Float.self).map(Double.init)
    bVals.append(contentsOf: repeatElement(0, count: max(0, nfilt - bVals.count)))
    aVals.append(contentsOf: repeatElement(0, count: max(0, nfilt - aVals.count)))
    return try filtfiltDouble(b: bVals, a: aVals, signal: signal)
}

/// Zero-phase filtering with the coefficients already in Double.
///
/// Both passes and the padding run in Double, from one conversion. Rounding the
/// forward pass back to Float32 before reversing it would hand the backward pass
/// the error this is here to avoid, and the backward pass amplifies it exactly
/// as the forward one did.
func filtfiltDouble(b: [Double], a: [Double], signal: MLXArray) throws -> MLXArray {
    // Minimum padding multiplier for edge reflection
    let paddingMultiplier = 3
    let padlen = paddingMultiplier * max(a.count, b.count)
    let actualPadlen = min(padlen, signal.shape[0] - 1)

    guard actualPadlen >= 1 else {
        throw FiltersError.signalTooShort
    }

    let x = signal.asArray(Float.self).map(Double.init)

    // Odd reflection about each endpoint: 2*x[0] - x[padlen...1] and
    // 2*x[n-1] - x[n-2 ... n-padlen-1].
    var xExt = [Double]()
    xExt.reserveCapacity(x.count + 2 * actualPadlen)
    let x0 = x[0], xn = x[x.count - 1]
    for i in stride(from: actualPadlen, to: 0, by: -1) { xExt.append(2 * x0 - x[i]) }
    xExt.append(contentsOf: x)
    for i in stride(from: x.count - 2, to: x.count - actualPadlen - 2, by: -1) {
        xExt.append(2 * xn - x[i])
    }

    let zi = lfilterZiDouble(b, a)

    let (y1, _) = lfilterDouble(b: b, a: a, x: xExt, zi: zi.map { $0 * xExt[0] })
    let reversed = Array(y1.reversed())
    let (y2, _) = lfilterDouble(b: b, a: a, x: reversed, zi: zi.map { $0 * reversed[0] })

    let y = y2.reversed()[actualPadlen..<(y2.count - actualPadlen)]
    return MLXArray(y.map { Float($0) })
}

/// Direct Form II transposed, evaluated in `Double` on the CPU.
///
/// This is deliberately not a GPU kernel, and the reason is worth stating because
/// it looks backwards. Every output depends on the previous one through the
/// filter state, so unlike a matmul or an FFT there is no independent work to
/// hand out. The implementation this replaced dispatched a Metal kernel at
/// `grid: (1,1,1)` - a single thread, so one lane of a 32-wide SIMD group on one
/// core, in order, with no other thread resident to hide latency behind. Measured
/// on an M1 Pro over 192000 samples: 122 ns/sample there against 15.6 ns/sample
/// on one CPU core, so a `filtfilt` went from 50.15 ms to 2.43 ms including every
/// MLXArray conversion. Unified memory is what makes the conversions free enough
/// to matter (0.03 ms round trip); this trade would not hold on a discrete GPU.
///
/// Staging the input through threadgroup memory with a cooperative load was tried
/// first and is bit-identical, but recovered only 9% - the cost is the dependency
/// chain, not memory.
///
/// `Double` rather than `Float`, because the recurrence is where the precision
/// goes. A narrow Butterworth puts its poles close to z=1 and amplifies round-off
/// hard: at a 187.5 Hz cutoff on 48 kHz the Float32 version measured 12.4 dB from
/// this one, 42.9 dB at 375 Hz and 59.3 dB at 562.5 Hz; by 4875 Hz it is
/// 124.9 dB and no longer matters.
/// Those low cutoffs are not exotic - `detectBandwidth` returns 187.5 Hz for a
/// full-scale 50 Hz hum or a loud kick drum. On Apple Silicon scalar Double costs
/// nothing here: this loop is latency-bound on the dependency chain rather than
/// throughput-bound, and it measured no slower than Float32.
///
/// Coefficients and initial conditions are still whatever the caller designed in
/// Float32; widening the recurrence does not make the filter exact, it stops the
/// accumulation from degrading a filter that was already quantized.
private func lfilterDouble(
    b: [Double],
    a: [Double],
    x: [Double],
    zi: [Double]
) -> (y: [Double], zf: [Double]) {
    let nfilt = max(b.count, a.count)
    var z = zi
    if z.count < nfilt - 1 {
        z.append(contentsOf: repeatElement(0, count: nfilt - 1 - z.count))
    }
    var y = [Double](repeating: 0, count: x.count)

    // Order 4 - `butterworth(order: 4, ...)`, which is what every caller in this
    // package designs - unrolled into registers. Everything else takes the
    // general loop.
    if nfilt == 5 {
        var z0 = z[0], z1 = z[1], z2 = z[2], z3 = z[3]
        let b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3], b4 = b[4]
        let a1 = a[1], a2 = a[2], a3 = a[3], a4 = a[4]
        x.withUnsafeBufferPointer { xp in
            y.withUnsafeMutableBufferPointer { yp in
                for i in 0..<xp.count {
                    let xv = xp[i]
                    let yv = b0 * xv + z0
                    z0 = b1 * xv + z1 - a1 * yv
                    z1 = b2 * xv + z2 - a2 * yv
                    z2 = b3 * xv + z3 - a3 * yv
                    z3 = b4 * xv - a4 * yv
                    yp[i] = yv
                }
            }
        }
        z[0] = z0; z[1] = z1; z[2] = z2; z[3] = z3
    } else {
        for i in 0..<x.count {
            let xv = x[i]
            let yv = b[0] * xv + z[0]
            // Ascending, so z[j+1] is still the previous sample's value when read.
            for j in 0..<(nfilt - 2) {
                z[j] = b[j + 1] * xv + z[j + 1] - a[j + 1] * yv
            }
            z[nfilt - 2] = b[nfilt - 1] * xv - a[nfilt - 1] * yv
            y[i] = yv
        }
    }

    return (y, z)
}

/// Initial conditions that put the filter in steady state for a step input.
///
/// This is scipy's `lfilter_zi`: the solution of `(I - A^T) zi = B`, where `A` is
/// the companion matrix of `a` and `B[i] = b[i+1] - a[i+1]*b[0]`. `filtfilt`
/// scales it by the first sample, so the filter starts already settled on that
/// value and contributes no startup transient of its own.
///
/// What was here before, and in the MLX Python reference this package was ported
/// alongside, was not that. It was a fabricated approximation - `dcGain` spread
/// linearly across the state - whose own comment said "this approximation works
/// well". It does, for well-damped filters, because the mismatch it leaves
/// decays in a few samples. It does not for filters whose poles sit near the
/// unit circle: at a 23976 Hz cutoff on 48 kHz it left a transient peaking at
/// 3.7e6 on a unit-amplitude tone, and at 23900 Hz, 5.1e4. With the real steady
/// state those are gone.
///
/// The elimination is tiny - `n-1` is 4 for the order-4 filters every caller
/// here designs - so it is written out rather than pulled from a solver.
private func lfilterZiDouble(_ b: [Double], _ a: [Double]) -> [Double] {
    let n = max(b.count, a.count)
    guard n > 1 else { return [] }
    let a0 = a[0]
    guard a0 != 0 else { return [Double](repeating: 0, count: n - 1) }
    let aN = a.map { $0 / a0 }
    let bN = b.map { $0 / a0 }
    let size = n - 1

    var m = [[Double]](repeating: [Double](repeating: 0, count: size), count: size)
    for i in 0..<size {
        m[i][0] = aN[i + 1]
        if i == 0 { m[i][0] += 1 } else { m[i][i] += 1 }
        if i + 1 < size { m[i][i + 1] -= 1 }
    }
    var rhs = [Double](repeating: 0, count: size)
    for i in 0..<size { rhs[i] = bN[i + 1] - aN[i + 1] * bN[0] }

    for col in 0..<size {
        var pivot = col
        for row in (col + 1)..<size where abs(m[row][col]) > abs(m[pivot][col]) { pivot = row }
        guard abs(m[pivot][col]) > 0 else { return [Double](repeating: 0, count: size) }
        if pivot != col { m.swapAt(pivot, col); rhs.swapAt(pivot, col) }
        for row in (col + 1)..<size {
            let factor = m[row][col] / m[col][col]
            guard factor != 0 else { continue }
            for k in col..<size { m[row][k] -= factor * m[col][k] }
            rhs[row] -= factor * rhs[col]
        }
    }
    var zi = [Double](repeating: 0, count: size)
    for row in stride(from: size - 1, through: 0, by: -1) {
        var sum = rhs[row]
        for k in (row + 1)..<size { sum -= m[row][k] * zi[k] }
        zi[row] = sum / m[row][row]
    }
    return zi
}

/// Direct Form II Transposed digital filter implementation.
public func lfilter(_ b: MLXArray, _ a: MLXArray, _ x: MLXArray, zi: MLXArray? = nil) -> (MLXArray, MLXArray) {
    let n = x.shape[0]
    let nfilt = max(a.shape[0], b.shape[0])
    
    // Pad coefficients
    var bPadded = b
    var aPadded = a
    if b.shape[0] < nfilt {
        bPadded = MLX.padded(b, widths: [IntOrPair([0, nfilt - b.shape[0]])])
    }
    if a.shape[0] < nfilt {
        aPadded = MLX.padded(a, widths: [IntOrPair([0, nfilt - a.shape[0]])])
    }
    
    // Normalize by a[0]
    let a0 = aPadded[0].item(Float.self)
    bPadded = bPadded / a0
    aPadded = aPadded / a0
    
    // Special case: FIR filter
    if nfilt == 1 {
        return (bPadded[0] * x, MLXArray([]))
    }
    
    // Check if it's effectively an FIR filter
    let firThreshold: Float = 1e-10
    let aMax = MLX.max(MLX.abs(aPadded[1...])).item(Float.self)
    if aMax < firThreshold {
        // Pure FIR filter - use convolution which is much faster
        let kernel = bPadded[.stride(by: -1)]
        let xPadded = MLX.padded(x, widths: [IntOrPair([nfilt-1, 0])], mode: .constant, value: MLXArray(0))
        let y = MLX.convolve(xPadded, kernel, mode: .valid)
        return (y[0..<n], MLXArray.zeros([nfilt-1]))
    }

    // The recurrence itself: Double, on the CPU. See ``lfilterDouble`` for why
    // that is faster than the single-thread Metal kernel it replaced, and why
    // the extra precision is not optional at low cutoffs.
    let bVals = bPadded.asArray(Float.self).map(Double.init)
    let aVals = aPadded.asArray(Float.self).map(Double.init)
    let xVals = x.asArray(Float.self).map(Double.init)
    let ziVals = zi.map { $0.asArray(Float.self).map(Double.init) }
        ?? [Double](repeating: 0, count: nfilt - 1)

    let (y, zf) = lfilterDouble(b: bVals, a: aVals, x: xVals, zi: ziVals)

    return (MLXArray(y.map { Float($0) }), MLXArray(zf.map { Float($0) }))
}

// MARK: - High-Level Filter Functions

/// Design and apply a Butterworth filter without ever narrowing to Float32.
///
/// The coefficients go straight from ``butterworthCoefficients`` into the
/// recurrence. Handing them through an MLXArray, as these functions used to,
/// rounds them to Float32 and re-creates the cancellation the Double design
/// exists to avoid - measured, that takes a 187.5 Hz highpass from exact back to
/// 35.9 dB of magnitude error, and puts a near-Nyquist pole back outside the
/// unit circle.
private func designAndFilter(
    _ signal: MLXArray,
    cutoff: Float,
    fs: Float,
    order: Int,
    filterType: String
) throws -> MLXArray {
    guard fs > 0 else { throw FiltersError.invalidSamplingFrequency }

    let nyquist = 0.5 * Double(fs)
    // Clamped away from the boundaries, where the design degenerates entirely:
    // at wn = 0 or 1 every pole sits exactly on the unit circle.
    let minNormalizedFreq = 0.001
    let maxNormalizedFreq = 0.999
    let wn = max(minNormalizedFreq, min(maxNormalizedFreq, Double(cutoff) / nyquist))

    let (b, a) = try butterworthCoefficients(order: order, wn: wn, filterType: filterType)
    return try filtfiltDouble(b: b, a: a, signal: signal)
}

/// Apply a lowpass Butterworth filter
///
/// - Note: This function expects a 1D audio signal. For multi-channel audio, process each channel separately.
public func lowpassFilter(
    _ signal: MLXArray,
    cutoff: Float,
    fs: Float,
    order: Int = 4
) throws -> MLXArray {
    try designAndFilter(signal, cutoff: cutoff, fs: fs, order: order, filterType: "low")
}

/// Apply a highpass Butterworth filter
/// - Note: This function expects a 1D audio signal. For multi-channel audio, process each channel separately.
public func highpassFilter(
    _ signal: MLXArray,
    cutoff: Float,
    fs: Float,
    order: Int = 4
) throws -> MLXArray {
    try designAndFilter(signal, cutoff: cutoff, fs: fs, order: order, filterType: "high")
}

/// Apply a bandpass Butterworth filter
/// - Note: This function expects a 1D audio signal. For multi-channel audio, process each channel separately.
public func bandpassFilter(
    _ signal: MLXArray,
    lowCutoff: Float,
    highCutoff: Float,
    fs: Float,
    order: Int = 4
) throws -> MLXArray {
    // Apply highpass then lowpass
    let highpassed = try highpassFilter(signal, cutoff: lowCutoff, fs: fs, order: order)
    return try lowpassFilter(highpassed, cutoff: highCutoff, fs: fs, order: order)
}
