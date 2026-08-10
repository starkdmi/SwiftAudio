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

/// Design a Butterworth filter
///
/// - Parameters:
///   - order: Filter order
///   - cutoff: Normalized cutoff frequency (0 to 1)
///   - filterType: Filter type ("low", "high", "band", "stop")
///   - fs: Sampling frequency (optional, for denormalized cutoff)
/// - Returns: Tuple of (b, a) filter coefficients
public func butterworth(
    order: Int,
    cutoff: Float,
    filterType: String = "low",
    fs: Float? = nil
) throws -> (b: MLXArray, a: MLXArray) {
    // Normalize cutoff if fs is provided
    let wn: Float
    if let fs = fs {
        guard fs > 0 else {
            throw FiltersError.invalidSamplingFrequency
        }
        wn = cutoff / (fs / 2.0)
    } else {
        wn = cutoff
    }
    
    // Generate analog Butterworth prototype poles
    let k = MLXArray(1...(order)).asType(.float32)
    let theta = Float.pi * (2 * k - 1) / (2 * Float(order))
    
    // s-plane poles on unit circle
    let poles_s = -MLX.sin(theta) + (-MLX.cos(theta)).asImaginary()
    
    // Prewarp the frequency for bilinear transform
    let fsNorm: Float = 2.0
    let warped = 2.0 * fsNorm * tan(Float.pi * wn / 2.0)
    
    // Apply frequency transformation
    let poles_s_transformed: MLXArray
    switch filterType {
    case "low":
        poles_s_transformed = poles_s * warped
    case "high":
        poles_s_transformed = warped / poles_s
    default:
        throw FiltersError.unsupportedFilterType(filterType)
    }
    
    // Bilinear transform
    let poles_z = (2*fsNorm + poles_s_transformed) / (2*fsNorm - poles_s_transformed)
    
    // Zeros in z-domain
    let zeros_z: MLXArray
    switch filterType {
    case "low":
        zeros_z = MLXArray.ones([order]) * -1.0  // at z=-1
    case "high":
        zeros_z = MLXArray.ones([order])         // at z=1
    default:
        zeros_z = MLXArray.ones([order]) * -1.0
    }
    
    // Build polynomials
    var b = MLXArray([Float(1.0)])
    var a = MLXArray([Float(1.0)])
    
    // Numerator: product of (z - zero_i)
    for i in 0..<order {
        let zero = zeros_z[i]
        let poly = MLXArray([1.0, -zero.item(Float.self)])
        b = polyMultiply(b, poly)
    }
    
    // Denominator: product of (z - pole_i)
    for i in 0..<order {
        let pole = poles_z[i]
        let one = MLXArray(real: 1.0, imaginary: 0.0)
        let poly = stacked([one, -pole], axis: 0)
        a = polyMultiply(a, poly)
    }
    a = a.realPart()
    
    // Calculate gain for proper normalization
    switch filterType {
    case "low":
        // Unity gain at DC (z=1)
        let b_sum = MLX.sum(b)
        let a_sum = MLX.sum(a)
        let gain = a_sum / b_sum
        b = b * gain
    case "high":
        // Unity gain at Nyquist (z=-1)
        let signs = MLXArray((0..<b.shape[0]).map { Float(($0 % 2 == 0) ? 1 : -1) })
        let b_sum = MLX.sum(b * signs)
        let a_sum = MLX.sum(a * signs)
        let gain = a_sum / b_sum
        b = b * gain
    default:
        break
    }
    
    // Normalize by a[0]
    let a0 = a[0]
    b = b / a0
    a = a / a0
    
    return (b, a)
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
    // Minimum padding multiplier for edge reflection
    let paddingMultiplier = 3
    let padlen = paddingMultiplier * max(a.shape[0], b.shape[0])
    let actualPadlen = min(padlen, signal.shape[0] - 1)

    guard actualPadlen >= 1 else {
        throw FiltersError.signalTooShort
    }

    // Both passes and the padding run in Double, in one conversion. Rounding the
    // forward pass back to Float32 before reversing it would hand the backward
    // pass a signal already carrying the error this is here to avoid, and the
    // backward pass amplifies it exactly as the forward one did.
    let nfilt = max(a.shape[0], b.shape[0])
    var bVals = b.asArray(Float.self).map(Double.init)
    var aVals = a.asArray(Float.self).map(Double.init)
    bVals.append(contentsOf: repeatElement(0, count: max(0, nfilt - bVals.count)))
    aVals.append(contentsOf: repeatElement(0, count: max(0, nfilt - aVals.count)))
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

    let zi = lfilterZiDouble(bVals, aVals)

    let (y1, _) = lfilterDouble(b: bVals, a: aVals, x: xExt, zi: zi.map { $0 * xExt[0] })
    let reversed = Array(y1.reversed())
    let (y2, _) = lfilterDouble(b: bVals, a: aVals, x: reversed, zi: zi.map { $0 * reversed[0] })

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

/// Initial conditions for `lfilterDouble`. This is an approximation of
/// scipy's steady-state initial conditions rather than the real thing, and the
/// MLX Python reference carries the identical approximation. Correcting it here
/// would break the agreement with that reference for no accuracy this filter is
/// short of.
private func lfilterZiDouble(_ b: [Double], _ a: [Double]) -> [Double] {
    let n = max(b.count, a.count)
    guard n > 1 else { return [] }

    let a0 = a[0]
    let aNorm = a.map { $0 / a0 }
    let bNorm = b.map { $0 / a0 }

    var zi = [Double](repeating: 0, count: n - 1)
    let sumA = aNorm.reduce(0, +)
    let sumB = bNorm.reduce(0, +)

    let dcGainThreshold = 1e-6
    if abs(sumA) > dcGainThreshold {
        let dcGain = sumB / sumA
        for i in 0..<(n - 1) {
            zi[i] = dcGain * (Double(n - 1 - i) / Double(n - 1)) * bNorm[0]
        }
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

/// Apply a lowpass Butterworth filter
///
/// - Note: This function expects a 1D audio signal. For multi-channel audio, process each channel separately.
/// - Important: Keep `cutoff` below about 0.85 of Nyquist. Approaching Nyquist,
///   the design puts its poles onto z = -1 and the Float32 coefficients lose the
///   margin. The passband holds until the very top; what degrades is
///   `filtfilt`'s edge transient, which on a 48 kHz signal reaches 2.5x at
///   22 kHz, 53x at 23 kHz and 9636x at 23812.5 Hz. By 23900 Hz the pole has
///   crossed the unit circle and the output diverges to NaN. Pre-dates the move
///   to a Double recurrence and is not fixed by it - the loss is in the
///   coefficients. See
///   `FiltersTests.testNearNyquistCutoffIsKnownBroken`.
public func lowpassFilter(
    _ signal: MLXArray,
    cutoff: Float,
    fs: Float,
    order: Int = 4
) throws -> MLXArray {
    let nyquist = 0.5 * fs
    // Avoid numerical issues at frequency boundaries
    let minNormalizedFreq: Float = 0.001
    let maxNormalizedFreq: Float = 0.999
    var wn = cutoff / nyquist
    wn = max(minNormalizedFreq, min(maxNormalizedFreq, wn))

    let (b, a) = try butterworth(order: order, cutoff: wn, filterType: "low")
    return try filtfilt(b, a, signal)
}

/// Apply a highpass Butterworth filter
/// - Note: This function expects a 1D audio signal. For multi-channel audio, process each channel separately.
public func highpassFilter(
    _ signal: MLXArray,
    cutoff: Float,
    fs: Float,
    order: Int = 4
) throws -> MLXArray {
    let nyquist = 0.5 * fs
    // Avoid numerical issues at frequency boundaries
    let minNormalizedFreq: Float = 0.001
    let maxNormalizedFreq: Float = 0.999
    var wn = cutoff / nyquist
    wn = max(minNormalizedFreq, min(maxNormalizedFreq, wn))

    let (b, a) = try butterworth(order: order, cutoff: wn, filterType: "high")
    return try filtfilt(b, a, signal)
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

// MARK: - Utility Functions

/// Polynomial multiplication using convolution
private func polyMultiply(_ p1: MLXArray, _ p2: MLXArray) -> MLXArray {
    let n1 = p1.shape[0]
    let n2 = p2.shape[0]
    
    if n1 == 0 || n2 == 0 {
        return MLXArray([])
    }
    
    // Check if complex
    let isComplex = p1.dtype == .complex64 || p2.dtype == .complex64
    let dtype: DType = isComplex ? .complex64 : .float32
    
    let p1Cast = p1.asType(dtype)
    let p2Cast = p2.asType(dtype)
    
    if isComplex {
        // Handle complex polynomial multiplication
        let p1Real = p1Cast.realPart()
        let p1Imag = p1Cast.imaginaryPart()
        let p2Real = p2Cast.realPart()
        let p2Imag = p2Cast.imaginaryPart()
        
        let realReal = MLX.convolve(p1Real, p2Real, mode: .full)
        let imagImag = MLX.convolve(p1Imag, p2Imag, mode: .full)
        let realImag = MLX.convolve(p1Real, p2Imag, mode: .full)
        let imagReal = MLX.convolve(p1Imag, p2Real, mode: .full)
        
        let resultReal = realReal - imagImag
        let resultImag = realImag + imagReal
        
        return resultReal + resultImag.asImaginary()
    } else {
        return MLX.convolve(p1Cast, p2Cast, mode: .full)
    }
}
