//
//  MelSpectrogramCacheTests.swift
//  AudioUtilsTests
//
//  What the mel basis and window caches are allowed to hand back.
//

import MLX
import XCTest

@testable import AudioUtils

final class MelSpectrogramCacheTests: XCTestCase {

    override func setUp() {
        super.setUp()
        clearMelSpectrogramCache()
    }

    override func tearDown() {
        clearMelSpectrogramCache()
        super.tearDown()
    }

    /// Two models with the same `fmax` and nothing else in common, in one process.
    ///
    /// The caches were keyed by `fmax` alone, and the window by a constant, so the
    /// second caller received the first's 1920-point window against its own
    /// 1024-point frames. MLX cannot broadcast that and calls `fatalError`, which no
    /// caller can catch. These two configurations are real: Chatterbox's S3Gen runs
    /// 1920/480 at 24 kHz, MossFormer2 SR runs 1024/256 at 48 kHz, and both pass
    /// fmax 8000.
    func testConfigurationsSharingFmaxDoNotShareABasisOrWindow() throws {
        let s3gen = MLXArray.zeros([1, 24_000])
        let superResolution = MLXArray.zeros([1, 48_000])

        let first = try melSpectrogram(
            s3gen, nFFT: 1920, numMels: 80, samplingRate: 24_000,
            hopSize: 480, winSize: 1920, fmin: 0, fmax: 8000
        )
        let second = try melSpectrogram(
            superResolution, nFFT: 1024, numMels: 80, samplingRate: 48_000,
            hopSize: 256, winSize: 1024, fmin: 0, fmax: 8000
        )

        XCTAssertEqual(first.shape[1], 80)
        XCTAssertEqual(second.shape[1], 80)
        XCTAssertEqual(first.shape[2], 24_000 / 480, "24 kHz at hop 480")
        XCTAssertEqual(second.shape[2], 48_000 / 256, "48 kHz at hop 256")
    }

    /// The reverse order, which fails the same way for the same reason.
    func testOrderDoesNotDecideWhichCallerIsCorrect() throws {
        let superResolution = MLXArray.zeros([1, 48_000])
        let s3gen = MLXArray.zeros([1, 24_000])

        let first = try melSpectrogram(
            superResolution, nFFT: 1024, numMels: 80, samplingRate: 48_000,
            hopSize: 256, winSize: 1024, fmin: 0, fmax: 8000
        )
        let second = try melSpectrogram(
            s3gen, nFFT: 1920, numMels: 80, samplingRate: 24_000,
            hopSize: 480, winSize: 1920, fmin: 0, fmax: 8000
        )

        XCTAssertEqual(first.shape[2], 48_000 / 256)
        XCTAssertEqual(second.shape[2], 24_000 / 480)
    }

    /// The case that would never have crashed: same window size, different rate.
    ///
    /// Shapes agree, so a shared basis produces a plausible spectrogram off the
    /// wrong filter bank. Worth its own test precisely because nothing else would
    /// report it.
    func testSameWindowDifferentRateGetsItsOwnBasis() throws {
        let signal = MLXArray(
            (0..<32_000).map { sinf(2 * .pi * 440 * Float($0) / 32_000) }
        ).expandedDimensions(axis: 0)

        let at16k = try melSpectrogram(
            signal, nFFT: 1024, numMels: 80, samplingRate: 16_000,
            hopSize: 256, winSize: 1024, fmin: 0, fmax: 8000
        )
        let at32k = try melSpectrogram(
            signal, nFFT: 1024, numMels: 80, samplingRate: 32_000,
            hopSize: 256, winSize: 1024, fmin: 0, fmax: 8000
        )

        // Same samples and same framing, so any difference is the filter bank - and
        // there has to be one, because 8 kHz is Nyquist at 16 kHz and half of it at
        // 32 kHz.
        let difference = MLX.abs(at16k - at32k).max().item(Float.self)
        XCTAssertGreaterThan(
            difference, 1e-3,
            "a 16 kHz and a 32 kHz mel basis cannot produce the same spectrogram"
        )
    }
}
