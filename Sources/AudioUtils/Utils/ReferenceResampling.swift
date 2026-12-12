//
//  ReferenceResampling.swift
//  AudioUtils
//
//  Resamplers that reproduce two reference implementations: torchaudio's sinc
//  resampler and FFmpeg's default resampler.
//
//  A model's released pipeline resamples with one specific filter, and two correct
//  resamplers differ from each other by 27 to 48 dB on speech, almost all of it in the
//  top tenth of the band. Where the input has to equal what the reference pipeline
//  produced, the resampler has to be the same one. `PolyphaseResampling.swift` covers
//  scipy, resampy and Python mlx-audio; this file covers torchaudio and FFmpeg.
//

import Foundation
import Accelerate

// MARK: - torchaudio

/// The window `torchaudio.functional.resample` applies to its sinc.
public enum TorchaudioResamplingMethod: Sendable, Hashable {
    /// `sinc_interp_hann`, torchaudio's default.
    case sincInterpHann
    /// `sinc_interp_kaiser`. The default `beta` is torchaudio's.
    case sincInterpKaiser(beta: Double = 14.769656459379492)
}

/// `torchaudio.transforms.Resample(fromRate, toRate)` applied to one channel.
///
/// The defaults are torchaudio's: a Hann-windowed sinc, `lowpass_filter_width` 6 and
/// `rolloff` 0.99. That is the resampler in the released pipelines of Silero VAD
/// (`read_audio`), EnCodec (`convert_audio`), CSM (`load_prompt_audio`) and Chatterbox
/// (`S3Gen.embed_ref`).
///
/// What is reproduced, from `torchaudio.functional._get_sinc_resample_kernel` and
/// `_apply_sinc_resample_kernel`:
///
///   - The rates are reduced by their greatest common divisor to `orig` and `new`.
///   - Output `i` is a sum over input samples around time `i * orig / new`. The tap for
///     an input sample at distance `d` input samples from that time is
///     `sinc(t) * window(t) * base / orig`, with `base = min(orig, new) * rolloff` and
///     `t = d * base / orig`, and is zero for `|t| >= lowpassFilterWidth`.
///   - The fraction `-phase / new` in a tap's time is computed in `Float`, as torch's
///     default dtype makes it; everything else is in `Double`; the finished tap is
///     rounded to `Float`. This is what `transforms.Resample` does when it is given no
///     `dtype`.
///   - The input is zero outside its own samples.
///   - The output has `ceil(new * count / orig)` frames, with the quotient passed
///     through `Float` as torchaudio passes it.
///
/// Sums are accumulated in `Double` and rounded to `Float`; torch accumulates in `Float`.
/// Against `transforms.Resample` of torchaudio 2.11.0 the whole output, ends included, is
/// within 138 dB on noise and speech at twelve rate pairs, with equal frame counts.
///
/// `torchaudio.functional.resample` builds the same kernel in the waveform's dtype, so
/// for `Float` audio its taps come from single-precision arithmetic. Its output and this
/// function's agree to 103 dB or better.
///
/// With ``TorchaudioResamplingMethod/sincInterpKaiser(beta:)`` the window does not reach
/// zero at its edge, and torchaudio's kernel carries taps of about 1e-22 beyond it. Those
/// are left out here.
///
/// - Parameters:
///   - samples: Input, one channel.
///   - fromRate: Input sample rate. A rate of zero or less returns the input unchanged.
///   - toRate: Output sample rate. A rate of zero or less returns the input unchanged.
///   - lowpassFilterWidth: Zero crossings of the sinc on each side, at the lower rate.
///   - rolloff: Cutoff as a fraction of the lower Nyquist frequency, in (0, 1].
///   - method: Window.
public func resampleTorchaudio(
    _ samples: [Float],
    fromRate: Int,
    toRate: Int,
    lowpassFilterWidth: Int = 6,
    rolloff: Double = 0.99,
    method: TorchaudioResamplingMethod = .sincInterpHann
) -> [Float] {
    precondition(lowpassFilterWidth > 0, "lowpassFilterWidth must be positive")
    precondition(rolloff > 0 && rolloff <= 1, "rolloff must be in (0, 1]")
    guard fromRate > 0, toRate > 0, fromRate != toRate, !samples.isEmpty else { return samples }
    let divisor = greatestCommonDivisor(fromRate, toRate)
    let orig = fromRate / divisor
    let new = toRate / divisor

    let outputCount = Int(
        Float(Double(new) * Double(samples.count) / Double(orig)).rounded(.up))
    let phases = PhaseTable.phasesToBuild(up: new, outputCount: outputCount)
    let key: PhaseTableCache.Key
    switch method {
    case .sincInterpHann:
        key = PhaseTableCache.Key(
            kind: .torchaudioHann, up: new, down: orig, size: lowpassFilterWidth,
            first: rolloff.bitPattern, second: 0, phases: phases)
    case .sincInterpKaiser(let beta):
        key = PhaseTableCache.Key(
            kind: .torchaudioKaiser, up: new, down: orig, size: lowpassFilterWidth,
            first: rolloff.bitPattern, second: beta.bitPattern, phases: phases)
    }
    let table = PhaseTableCache.shared.table(for: key) {
        torchaudioTable(
            orig: orig, new: new, lowpassFilterWidth: lowpassFilterWidth, rolloff: rolloff,
            method: method, phases: phases)
    }
    return table.apply(to: samples, outputCount: outputCount, leading: .zeros, trailing: .zeros)
}

/// The first `phases` rows of torchaudio's kernel, each cut to the taps inside its window.
func torchaudioTable(
    orig: Int,
    new: Int,
    lowpassFilterWidth: Int,
    rolloff: Double,
    method: TorchaudioResamplingMethod,
    phases: Int
) -> PhaseTable {
    let width = Double(lowpassFilterWidth)
    let baseFrequency = Double(min(orig, new)) * rolloff
    // torchaudio's row has 2 * halfTaps + orig taps; tap j multiplies input sample
    // frame * orig + j - halfTaps.
    let halfTaps = Int((width * Double(orig) / baseFrequency).rounded(.up))
    let fullTaps = 2 * halfTaps + orig
    let scale = baseFrequency / Double(orig)
    // Input samples either side of the output's time that the window covers.
    let reach = width * Double(orig) / baseFrequency

    let beta: Double
    let kaiserDenominator: Double
    if case .sincInterpKaiser(let value) = method {
        // torchaudio holds beta in a float32 tensor.
        beta = Double(Float(value))
        kaiserDenominator = Double(Float(besselI0Series(beta)))
    } else {
        beta = 0
        kaiserDenominator = 1
    }

    var firstTap = [Int](repeating: 0, count: phases)
    var values = [[Float]](repeating: [], count: phases)
    var span = 1
    for phase in 0..<phases {
        let ramp = Double(Float(-phase) / Float(new))
        // The tap index at which t is zero for this phase.
        let centre = Double(halfTaps) - ramp * Double(orig)
        let low = max(0, Int((centre - reach).rounded(.down)))
        let high = min(fullTaps - 1, Int((centre + reach).rounded(.up)))
        var row = [Float]()
        row.reserveCapacity(high - low + 1)
        for j in low...high {
            var t = (ramp + Double(j - halfTaps) / Double(orig)) * baseFrequency
            if abs(t) >= width {
                row.append(0)
                continue
            }
            let window: Double
            switch method {
            case .sincInterpHann:
                let c = cos(t * Double.pi / width / 2)
                window = c * c
            case .sincInterpKaiser:
                let ratio = t / width
                window = besselI0Series(beta * (1 - ratio * ratio).squareRoot()) / kaiserDenominator
            }
            t *= Double.pi
            let sinc = t == 0 ? 1.0 : sin(t) / t
            row.append(Float(sinc * window * scale))
        }
        // Drop the zeros at both ends, which the bounds above overshoot by a tap or two.
        let leadingZeros = row.prefix(while: { $0 == 0 }).count
        if leadingZeros == row.count {
            firstTap[phase] = low
            values[phase] = [0]
        } else {
            let trailingZeros = row.reversed().prefix(while: { $0 == 0 }).count
            firstTap[phase] = low + leadingZeros
            values[phase] = Array(row[leadingZeros..<(row.count - trailingZeros)])
        }
        span = max(span, values[phase].count)
    }

    var rows = [Double](repeating: 0, count: phases * span)
    for phase in 0..<phases {
        for (j, value) in values[phase].enumerated() {
            rows[phase * span + j] = Double(value)
        }
    }
    return PhaseTable(
        up: new, down: orig, taps: span,
        offsets: firstTap.map { $0 - halfTaps }, rows: rows)
}

// MARK: - FFmpeg

/// The output of `ffmpeg -i input -ar toRate` for one channel: FFmpeg's default
/// resampler with its default options.
///
/// This is the resampler in front of Whisper: `whisper.audio.load_audio` runs
/// `ffmpeg -ac 1 -ar 16000 -f s16le` and divides the 16-bit result by 32768. Follow this
/// function with ``roundedToInt16Scale(_:)`` for that.
///
/// The filter is a Kaiser-windowed sinc defined by three options `ffmpeg -h full` lists
/// for its resampler, at their defaults: `filter_size` 32, `kaiser_beta` 9 and a cutoff
/// of 0.97. With `factor = min(1, cutoff * toRate / fromRate)`:
///
///   - Each output sample is a sum over `ceil(filterSize / factor)` input samples,
///     rounded up to an even count, centred on the output's own time.
///   - The weight of an input sample at distance `d` from that time is
///     `sinc(factor * d) * I0(beta * sqrt(1 - (d / halfCount)^2))`.
///   - Every phase is divided by the weight sum of the phase that falls exactly on an
///     input sample. Phases are not normalised one by one.
///   - Before the first sample the signal is mirrored without repeating the first
///     sample; after the last it is mirrored with the last sample repeated.
///   - The rates are reduced by their greatest common divisor and every phase is
///     evaluated exactly, for any ratio.
///
/// The options are FFmpeg's published ones. The other rules were established by comparing
/// output with FFmpeg 9.0.2 on impulses and noise; no FFmpeg source was used. Against that
/// build the whole output, ends included, is within 138 dB on noise and speech at twelve
/// rate pairs, and within 127 dB at reduced ratios as large as 16001 / 44100. After
/// 16-bit rounding 99.97% or more of the samples are identical and none differs by more
/// than one step, for float and for 16-bit input files alike.
///
/// What differs is the number of frames. This function returns
/// `ceil(count * toRate / fromRate)`. FFmpeg returns that many or one fewer: one fewer for
/// about a third of the lengths at 48 and 44.1 to 16 kHz, never when upsampling in the
/// cases measured. For input shorter than the filter (100 samples at 48 to 16 kHz) it
/// returns fewer still, and nothing below about two thirds of the filter's length, where
/// this function mirrors the input as often as it needs to. In every case the frames
/// FFmpeg writes equal the first frames of this function's output.
///
/// - Parameters:
///   - samples: Input, one channel.
///   - fromRate: Input sample rate. A rate of zero or less returns the input unchanged.
///   - toRate: Output sample rate. A rate of zero or less returns the input unchanged.
///   - filterSize: FFmpeg's `filter_size`.
///   - cutoff: FFmpeg's `cutoff`, in (0, 1].
///   - kaiserBeta: FFmpeg's `kaiser_beta`.
public func resampleFFmpeg(
    _ samples: [Float],
    fromRate: Int,
    toRate: Int,
    filterSize: Int = 32,
    cutoff: Double = 0.97,
    kaiserBeta: Double = 9.0
) -> [Float] {
    precondition(filterSize > 0, "filterSize must be positive")
    precondition(cutoff > 0 && cutoff <= 1, "cutoff must be in (0, 1]")
    precondition(kaiserBeta >= 0, "kaiserBeta must not be negative")
    guard fromRate > 0, toRate > 0, fromRate != toRate, !samples.isEmpty else { return samples }
    let divisor = greatestCommonDivisor(fromRate, toRate)
    let up = toRate / divisor
    let down = fromRate / divisor

    let outputCount = expectedOutputFrames(inputFrames: samples.count, fromRate: down, toRate: up)
    let phases = PhaseTable.phasesToBuild(up: up, outputCount: outputCount)
    let key = PhaseTableCache.Key(
        kind: .ffmpeg, up: up, down: down, size: filterSize,
        first: cutoff.bitPattern, second: kaiserBeta.bitPattern, phases: phases)
    let table = PhaseTableCache.shared.table(for: key) {
        ffmpegTable(
            up: up, down: down, filterSize: filterSize, cutoff: cutoff,
            kaiserBeta: kaiserBeta, phases: phases)
    }
    return table.apply(
        to: samples, outputCount: outputCount, leading: .mirror, trailing: .mirrorRepeatingEdge)
}

/// The first `phases` rows of FFmpeg's default filter for `up / down`.
func ffmpegTable(
    up: Int,
    down: Int,
    filterSize: Int,
    cutoff: Double,
    kaiserBeta: Double,
    phases: Int
) -> PhaseTable {
    let factor = min(1.0, cutoff * Double(up) / Double(down))
    var taps = Int((Double(filterSize) / factor).rounded(.up))
    if taps % 2 != 0 { taps += 1 }
    let half = taps / 2

    // Tap j of phase p multiplies input sample frame * down + whole(p) - half + 1 + j,
    // which is at distance j - half + 1 - fraction(p) from the output's time.
    var rows = [Double](repeating: 0, count: phases * taps)
    var offsets = [Int](repeating: 0, count: phases)
    for phase in 0..<phases {
        let whole = (phase * down) / up
        let fraction = Double((phase * down) % up) / Double(up)
        offsets[phase] = whole - half + 1
        for j in 0..<taps {
            let distance = Double(j - half + 1) - fraction
            let x = factor * distance * Double.pi
            let sinc = x == 0 ? 1.0 : sin(x) / x
            let ratio = distance / Double(half)
            let window = besselI0Series(kaiserBeta * max(0, 1 - ratio * ratio).squareRoot())
            rows[phase * taps + j] = sinc * window
        }
    }
    // Phase 0 is always built and always falls on an input sample.
    var phaseZeroSum = 0.0
    vDSP_sveD(rows, 1, &phaseZeroSum, vDSP_Length(taps))
    if phaseZeroSum != 0 {
        var scale = 1 / phaseZeroSum
        vDSP_vsmulD(rows, 1, &scale, &rows, 1, vDSP_Length(rows.count))
    }
    return PhaseTable(up: up, down: down, taps: taps, offsets: offsets, rows: rows)
}

/// Rounds each sample to the nearest multiple of 1/32768 inside the 16-bit range, ties
/// to even: what writing signed 16-bit PCM and dividing by 32768 does to float audio.
public func roundedToInt16Scale(_ samples: [Float]) -> [Float] {
    guard !samples.isEmpty else { return samples }
    var output = [Float](repeating: 0, count: samples.count)
    samples.withUnsafeBufferPointer { source in
        output.withUnsafeMutableBufferPointer { destination in
            for i in 0..<source.count {
                // Exact in Float: the product is a power-of-two scaling, and the rounded,
                // clipped value is an integer of at most 16 bits.
                let scaled = (source[i] * 32768).rounded(.toNearestOrEven)
                destination[i] = min(max(scaled, -32768), 32767) / 32768
            }
        }
    }
    return output
}

// MARK: - Designs for the polyphase engine

public extension ResamplerDesign {
    /// The constants of Python mlx-audio's `resample_audio` (`mlx_audio/resample.py`),
    /// which builds its filter as ``resamplePolyphase(_:fromRate:toRate:design:)`` does:
    /// `firwin(2 * 64 * max(up, down) + 1, rolloff / max(up, down), kaiser beta)` passed
    /// to `resample_poly(padtype="edge")`. With this design the two agree to 152 dB.
    ///
    /// torchaudio's documentation gives the same three numbers as its equivalent of
    /// `kaiser_best`; they are not resampy's, which are ``kaiserBest``.
    static let mlxAudio = ResamplerDesign(
        zeroCrossings: 64, beta: 14.769656459379492, rolloff: 0.9475937167399596
    )

    /// One Kaiser-windowed sinc for soxr's HQ specification.
    ///
    /// soxr's header gives HQ as a passband to 0.913 of Nyquist, a stopband from 1.0 and
    /// 20-bit precision, which is 126.4 dB. Kaiser's formulas turn that into a filter:
    /// cutoff at the middle of the transition band, `beta = 0.1102 * (A - 8.7)`, and a
    /// length of `(A - 7.95) / (2.285 * transition width)`.
    ///
    /// soxr HQ is what `librosa.load` and `librosa.resample` use by default from
    /// librosa 0.10. soxr is not one Kaiser-windowed sinc, so this design approximates
    /// it: 70 to 75 dB on speech and 52 to 54 dB on white noise, against 34 dB for
    /// ``kaiserBest``. Below soxr's passband edge the two agree to 99 dB or better at
    /// 48 to 16 kHz; the difference is in the transition band.
    static let soxrHQSpecification = ResamplerDesign(
        zeroCrossings: 95, beta: 12.97413252, rolloff: 0.9565
    )
}

// MARK: - Engine

/// What a ``PhaseTable`` reads beyond an end of its input.
enum EdgeExtension: Sendable {
    /// Zeros.
    case zeros
    /// The signal mirrored about its end sample, which is not repeated: `c b | a b c`.
    case mirror
    /// The signal mirrored about the gap beyond its end sample, which is repeated:
    /// `b a | a b c`.
    case mirrorRepeatingEdge

    /// How far inside the signal, counted from the end sample, the sample `distance`
    /// places beyond that end comes from; `nil` for zero. Mirroring continues back and
    /// forth for distances beyond the signal's length.
    func source(distance: Int, count: Int) -> Int? {
        switch self {
        case .zeros:
            return nil
        case .mirror:
            if count == 1 { return 0 }
            let period = 2 * (count - 1)
            let m = distance % period
            return m < count ? m : period - m
        case .mirrorRepeatingEdge:
            let period = 2 * count
            let m = (distance - 1) % period
            return m < count ? m : period - 1 - m
        }
    }
}

/// A resampling filter stored as one row of taps per output phase.
///
/// Output `k` belongs to frame `k / up` and phase `k % up`. It is the dot product of that
/// phase's row with the `taps` input samples starting at `frame * down + offsets[phase]`.
/// A table may hold fewer than `up` rows when the output is shorter than one frame.
struct PhaseTable: Sendable {
    let up: Int
    let down: Int
    let taps: Int
    let offsets: [Int]
    let rows: [Double]

    /// Tables for more phases than this are built only as far as the output needs and
    /// are not cached: 44,099 Hz to 16 kHz has 16,000 phases.
    static let cachedPhaseLimit = 4096

    /// Input samples converted to `Double` per block of ``apply(to:outputCount:leading:trailing:)``.
    static let blockInputSamples = 32_768

    static func phasesToBuild(up: Int, outputCount: Int) -> Int {
        up <= cachedPhaseLimit ? up : min(up, max(outputCount, 1))
    }

    /// The first `outputCount` output samples for `samples`.
    ///
    /// The input is converted to `Double` one block at a time, so memory beyond the
    /// output is a fixed few hundred kilobytes whatever the input length.
    func apply(
        to samples: [Float],
        outputCount: Int,
        leading: EdgeExtension,
        trailing: EdgeExtension
    ) -> [Float] {
        guard outputCount > 0, !samples.isEmpty else { return [] }
        let phaseCount = offsets.count
        precondition(
            phaseCount == up || outputCount <= phaseCount, "table has too few phases for the output")
        let count = samples.count
        let lowestOffset = offsets.min()!
        let highestOffset = offsets.max()!
        let totalFrames = (outputCount + up - 1) / up
        let framesPerBlock = max(1, Self.blockInputSamples / down)
        let reach = highestOffset - lowestOffset + taps

        var output = [Float](repeating: 0, count: outputCount)
        var scratch = [Double](repeating: 0, count: (framesPerBlock - 1) * down + reach)

        samples.withUnsafeBufferPointer { source in
            rows.withUnsafeBufferPointer { table in
                offsets.withUnsafeBufferPointer { offset in
                    output.withUnsafeMutableBufferPointer { out in
                        scratch.withUnsafeMutableBufferPointer { block in
                            var firstFrame = 0
                            while firstFrame < totalFrames {
                                let frames = min(framesPerBlock, totalFrames - firstFrame)
                                let length = (frames - 1) * down + reach
                                // Input index of block[0].
                                let origin = firstFrame * down + lowestOffset

                                // The part of the block inside the input.
                                let insideStart = max(origin, 0)
                                let insideEnd = min(origin + length, count)
                                if insideEnd > insideStart {
                                    vDSP_vspdp(
                                        source.baseAddress! + insideStart, 1,
                                        block.baseAddress! + (insideStart - origin), 1,
                                        vDSP_Length(insideEnd - insideStart))
                                }
                                // The parts before the first sample and after the last.
                                if origin < 0 {
                                    for index in origin..<min(0, origin + length) {
                                        let from = leading.source(distance: -index, count: count)
                                        block[index - origin] = from.map { Double(source[$0]) } ?? 0
                                    }
                                }
                                if origin + length > count {
                                    for index in max(count, origin)..<(origin + length) {
                                        let from = trailing.source(
                                            distance: index - (count - 1), count: count)
                                        block[index - origin] =
                                            from.map { Double(source[count - 1 - $0]) } ?? 0
                                    }
                                }

                                var k = firstFrame * up
                                for frame in 0..<frames {
                                    // Block index of this frame's input sample at offset zero.
                                    let frameStart = frame * down - lowestOffset
                                    var phase = 0
                                    while phase < up && k < outputCount {
                                        var sum = 0.0
                                        vDSP_dotprD(
                                            block.baseAddress! + (frameStart + offset[phase]), 1,
                                            table.baseAddress! + phase * taps, 1,
                                            &sum, vDSP_Length(taps))
                                        out[k] = Float(sum)
                                        k += 1
                                        phase += 1
                                    }
                                }
                                firstFrame += frames
                            }
                        }
                    }
                }
            }
        }
        return output
    }
}

/// Tables built for recent calls.
///
/// A table depends only on the two rates and the filter options, and a pipeline converts
/// between the same few rates for its whole life. The common tables are small - 160
/// phases of 36 taps for 44.1 to 16 kHz with torchaudio's defaults - but building one
/// costs a sine and a cosine or a Bessel series per tap, which is the whole cost of
/// resampling a short chunk.
final class PhaseTableCache: @unchecked Sendable {
    enum Kind: Hashable {
        case torchaudioHann
        case torchaudioKaiser
        case ffmpeg
    }

    struct Key: Hashable {
        let kind: Kind
        let up: Int
        let down: Int
        let size: Int
        let first: UInt64
        let second: UInt64
        let phases: Int
    }

    static let shared = PhaseTableCache()

    private let lock = NSLock()
    private var entries: [(key: Key, table: PhaseTable)] = []
    private let capacity = 8

    func table(for key: Key, build: () -> PhaseTable) -> PhaseTable {
        guard key.up <= PhaseTable.cachedPhaseLimit else { return build() }

        lock.lock()
        if let index = entries.firstIndex(where: { $0.key == key }) {
            let entry = entries.remove(at: index)
            entries.append(entry)
            lock.unlock()
            return entry.table
        }
        lock.unlock()

        // Built outside the lock. Two threads racing on a cold key build the same table.
        let table = build()

        lock.lock()
        if !entries.contains(where: { $0.key == key }) {
            entries.append((key, table))
            if entries.count > capacity {
                entries.removeFirst()
            }
        }
        lock.unlock()
        return table
    }

    /// Drops every cached table.
    func removeAll() {
        lock.lock()
        entries.removeAll()
        lock.unlock()
    }

    var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return entries.count
    }
}

/// Modified Bessel function of the first kind, order zero, by its power series.
///
/// Accurate to the last few bits of `Double` over the arguments a Kaiser window uses
/// (0 to about 20), where every term is positive and the series converges in under 60
/// terms.
func besselI0Series(_ x: Double) -> Double {
    let quarter = x * x / 4
    var term = 1.0
    var sum = 1.0
    var k = 1.0
    while term > sum * 1e-17 {
        term *= quarter / (k * k)
        sum += term
        k += 1
    }
    return sum
}
