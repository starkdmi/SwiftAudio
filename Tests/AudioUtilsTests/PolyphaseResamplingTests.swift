//
//  PolyphaseResamplingTests.swift
//  AudioUtilsTests
//
//  What the polyphase resampler is allowed to compute.
//

import XCTest
@testable import AudioUtils

/// Pins the arithmetic of ``resamplePolyphase(_:up:down:design:kernel:)``.
///
/// The engine reproduces `scipy.signal.resample_poly(..., padtype: "edge")`, which
/// makes it the one resampler here with an external definition of correct rather than
/// a subjective one. Two halves, checked separately:
///
///   - ``PolyphaseKernel/scalarReference`` sums in scipy's order and must reproduce
///     stored checksums *bit-for-bit*. Those checksums were taken from a plain
///     `[Double]` port of scipy, so anything that shifts the numerics fails here.
///   - ``PolyphaseKernel/vectorized`` splits the accumulation four ways and
///     ``PolyphaseKernel/accelerate`` leaves it to vDSP. Both reassociate, and both
///     are held to one Float ulp. Across the sweep below each agrees with the
///     reference on every sample exactly: reassociating a `Double` accumulator moves
///     the result ~1e-16 relative and the result is rounded to Float32 whose quantum
///     is ~6e-8, so a differing sample would need the `Double` value to sit within
///     1e-16 of a Float32 rounding tie. The bound is one ulp because that is what is
///     *guaranteed*.
///
/// Which of the two an entry point uses depends on how the module was compiled, so
/// both are named explicitly here and both are checked in either build.
///
/// These run on `[Float]` and Accelerate only - no MLX operation is evaluated, so
/// they need no Metal device and no metallib.
final class PolyphaseResamplingTests: XCTestCase {

    // MARK: - Fixtures

    /// Deterministic input: a tone comb plus a little hiss, so the filter has content
    /// in its stopband rather than resampling silence.
    private func signal(count: Int, sampleRate: Int) -> [Float] {
        var state: UInt64 = 0x2545F4914F6CDD1D
        func next() -> Double {
            state ^= state << 13
            state ^= state >> 7
            state ^= state << 17
            return Double(state % 2_000_003) / 1_000_001.5 - 1.0
        }
        var out = [Float](repeating: 0, count: count)
        for i in 0..<count {
            let t = Double(i) / Double(sampleRate)
            var v = 0.0
            for f in stride(from: 110.0, through: 9000.0, by: 430.0) {
                v += sin(2 * .pi * f * t + f)
            }
            v = v / 21.0 + 0.02 * next()
            out[i] = Float(v)
        }
        return out
    }

    private func checksum(_ samples: [Float]) -> UInt64 {
        var hash: UInt64 = 0xcbf29ce484222325
        for value in samples {
            var bits = value.bitPattern
            for _ in 0..<4 {
                hash ^= UInt64(bits & 0xff)
                hash = hash &* 0x100000001b3
                bits >>= 8
            }
        }
        return hash
    }

    // MARK: - Bit-exactness

    /// FNV-1a over the output bit patterns, from a straight `[Double]` port of
    /// `resample_poly(padtype: "edge")`.
    ///
    /// Not a specification of correct resampling - a specification that the engine's
    /// scalar path computes what that port computed.
    func testScalarReferenceMatchesStoredChecksums() {
        let expected: [(fromRate: Int, toRate: Int, count: Int, checksum: UInt64)] = [
            (24000, 16000, 16000, 0xa2d6e498f4ea5134),
            (48000, 16000, 16000, 0xbd5b2855e329b5af),
            (22050, 16000, 16000, 0xa50b2d32a736db2c)
        ]

        for expectation in expected {
            let x = signal(count: expectation.fromRate, sampleRate: expectation.fromRate)
            let divisor = greatestCommonDivisor(expectation.fromRate, expectation.toRate)
            let y = resamplePolyphase(
                x,
                up: expectation.toRate / divisor,
                down: expectation.fromRate / divisor,
                design: .kaiserBest,
                kernel: .scalarReference
            )
            XCTAssertEqual(y.count, expectation.count)
            XCTAssertEqual(
                checksum(y), expectation.checksum,
                String(
                    format: "%d -> %d changed: got 0x%016llx, expected 0x%016llx",
                    expectation.fromRate, expectation.toRate, checksum(y), expectation.checksum
                )
            )
        }
    }

    // MARK: - Vectorized and Accelerate against scalar

    /// Both rate directions, integer and coprime ratios, and lengths on either side
    /// of one filter span, through each of the two fast kernels.
    ///
    /// Lengths vary *within* a rate pair on purpose: `nPostPad` depends on the input
    /// length while the cached taps do not, so a cache wrongly holding anything
    /// length-dependent shows up as a second call disagreeing with the first.
    func testFastKernelsMatchScalarWithinOneULP() {
        let ratePairs = [
            (24000, 16000), (48000, 16000), (22050, 16000), (44100, 16000),
            (16000, 24000), (44100, 48000), (48000, 24000), (8000, 16000)
        ]
        let lengths = [1, 2, 7, 63, 137, 512, 4001]
        let designs: [(String, ResamplerDesign)] = [
            ("kaiser_best", .kaiserBest), ("scipy_default", .scipyDefault)
        ]

        for (name, design) in designs {
            for (fromRate, toRate) in ratePairs {
                let divisor = greatestCommonDivisor(fromRate, toRate)
                let up = toRate / divisor
                let down = fromRate / divisor

                for n in lengths {
                    let x = signal(count: n, sampleRate: fromRate)
                    let reference = resamplePolyphase(
                        x, up: up, down: down, design: design, kernel: .scalarReference
                    )
                    let kernels: [(String, PolyphaseKernel)] = [
                        ("vectorized", .vectorized), ("accelerate", .accelerate)
                    ]
                    for (kernelName, kernel) in kernels {
                        let fast = resamplePolyphase(
                            x, up: up, down: down, design: design, kernel: kernel
                        )
                        let label = "\(kernelName) \(name) \(fromRate)->\(toRate) n=\(n)"

                        XCTAssertEqual(fast.count, reference.count, "\(label) length")
                        guard fast.count == reference.count else { continue }

                        for i in 0..<reference.count {
                            let tolerance = max(reference[i].ulp, fast[i].ulp)
                            let delta = abs(fast[i] - reference[i])
                            if delta > tolerance {
                                XCTFail("\(label) sample \(i): \(fast[i]) vs \(reference[i]), "
                                        + "delta \(delta) exceeds one ulp \(tolerance)")
                                return
                            }
                        }
                    }
                }
            }
        }
    }

    // MARK: - Which kernel a caller gets

    /// A debug build gets vDSP and an optimised one the hand-written kernel.
    ///
    /// Whether this module was compiled with optimisation is found here without the
    /// `DEBUG` condition the library switches on: `assert` evaluates its argument only
    /// in an unoptimised build. If a build system stopped defining `DEBUG` for debug
    /// builds, the library would quietly fall back to the slow kernel there, and this
    /// is what would say so.
    func testPreferredKernelFollowsTheBuild() {
        var unoptimised = false
        assert({ unoptimised = true; return true }())
        XCTAssertEqual(PolyphaseKernel.preferred, unoptimised ? .accelerate : .vectorized)

        // And it is what a caller who names no kernel gets.
        let x = signal(count: 3000, sampleRate: 24000)
        XCTAssertEqual(
            resamplePolyphase(x, fromRate: 24000, toRate: 16000),
            resamplePolyphase(x, up: 2, down: 3, kernel: .preferred))
    }

    // MARK: - Rate-pair entry point

    /// The `fromRate`/`toRate` overload must reduce the ratio the same way, and pass
    /// identity through untouched.
    func testRatePairEntryPointAgreesWithReducedRatio() {
        let x = signal(count: 3000, sampleRate: 24000)

        let viaRates = resamplePolyphase(x, fromRate: 24000, toRate: 16000)
        let viaRatio = resamplePolyphase(x, up: 2, down: 3)
        XCTAssertEqual(viaRates, viaRatio)

        XCTAssertEqual(resamplePolyphase(x, fromRate: 16000, toRate: 16000), x)
        XCTAssertTrue(resamplePolyphase([Float](), fromRate: 24000, toRate: 16000).isEmpty)
    }

    // MARK: - Anti-aliasing

    /// The point of the design: content above the target Nyquist must not fold back.
    ///
    /// A tone at 10 kHz resampled 24k -> 16k has nowhere to go - it is above the
    /// 8 kHz Nyquist - so a correct band-limited resampler leaves near-silence, while
    /// a pure interpolator folds it to 6 kHz at nearly full amplitude. This is what
    /// separates ``resamplePolyphase(_:fromRate:toRate:design:)`` from
    /// ``resampleCubic(_:fromRate:toRate:outputLength:)``, and it is worth asserting
    /// rather than trusting.
    func testRejectsContentAboveTheTargetNyquist() {
        let fromRate = 24000
        let toRate = 16000
        let count = fromRate
        let tone = (0..<count).map { i -> Float in
            Float(sin(2 * .pi * 10000 * Double(i) / Double(fromRate)))
        }

        func rms(_ samples: ArraySlice<Float>) -> Double {
            guard !samples.isEmpty else { return 0 }
            let sum = samples.reduce(0.0) { $0 + Double($1) * Double($1) }
            return (sum / Double(samples.count)).squareRoot()
        }

        let banded = resamplePolyphase(tone, fromRate: fromRate, toRate: toRate)
        let interpolated = resampleCubic(
            tone, fromRate: Float(fromRate), toRate: Float(toRate),
            outputLength: expectedOutputFrames(inputFrames: count, fromRate: fromRate, toRate: toRate)
        )

        // Skip the filter's own transient at each end.
        let guardBand = 400
        let bandedRMS = rms(banded[guardBand..<(banded.count - guardBand)])
        let interpolatedRMS = rms(interpolated[guardBand..<(interpolated.count - guardBand)])

        XCTAssertLessThan(bandedRMS, 0.01, "10 kHz should not survive a resample to 16 kHz")
        XCTAssertGreaterThan(interpolatedRMS, 0.5, "cubic is expected to alias it through")
        XCTAssertGreaterThan(
            20 * log10(interpolatedRMS / max(bandedRMS, 1e-12)), 40,
            "the band-limited path should reject the alias by tens of dB"
        )
    }

    // MARK: - Cache

    /// The design cache must change how long a call takes and nothing else.
    func testDesignCacheDoesNotChangeResults() {
        DesignedFilterCache.shared.removeAll()

        let plan = [(24000, 16000, 3000), (22050, 16000, 5000), (24000, 16000, 7001),
                    (22050, 16000, 2048), (24000, 16000, 3000)]
        var firstByKey: [String: [Float]] = [:]

        for (fromRate, toRate, n) in plan {
            let x = signal(count: n, sampleRate: fromRate)
            let y = resamplePolyphase(x, fromRate: fromRate, toRate: toRate)
            let key = "\(fromRate)->\(toRate)/\(n)"
            if let previous = firstByKey[key] {
                XCTAssertEqual(y, previous, "\(key) differed on a warm cache")
            } else {
                firstByKey[key] = y
            }
        }
    }

    /// Racing on a cold key may duplicate work; it may not hand back a wrong filter.
    func testDesignCacheIsSafeUnderConcurrentUse() {
        DesignedFilterCache.shared.removeAll()

        let at24k = signal(count: 4001, sampleRate: 24000)
        let at22k = signal(count: 4001, sampleRate: 22050)
        let expected = resamplePolyphase(at24k, up: 2, down: 3, kernel: .scalarReference)

        let collector = Collector()
        DispatchQueue.concurrentPerform(iterations: 32) { index in
            if index % 2 == 0 {
                collector.add(resamplePolyphase(at24k, up: 2, down: 3))
            } else {
                // Second rate pair, to keep the cache contended: 22.05k -> 16k
                // reduces to 320/441 and designs a 44101-tap filter.
                _ = resamplePolyphase(at22k, up: 320, down: 441)
            }
        }

        let results = collector.drain()
        XCTAssertEqual(results.count, 16)
        for y in results {
            XCTAssertEqual(y.count, expected.count)
            guard y.count == expected.count else { continue }
            for i in 0..<y.count {
                XCTAssertLessThanOrEqual(
                    abs(y[i] - expected[i]), max(y[i].ulp, expected[i].ulp),
                    "concurrent result diverged at sample \(i)"
                )
            }
        }
    }
}

/// Locked box for results gathered off `concurrentPerform`.
private final class Collector: @unchecked Sendable {
    private let lock = NSLock()
    private var values: [[Float]] = []

    func add(_ value: [Float]) {
        lock.lock()
        values.append(value)
        lock.unlock()
    }

    func drain() -> [[Float]] {
        lock.lock()
        defer { lock.unlock() }
        return values
    }
}
