//
//  ISTFTTests.swift
//  AudioUtilsTests
//
//  The inverse STFT's overlap normalization
//

import XCTest
import MLX
@testable import AudioUtils

/// What ``istft(real:imag:nFFT:hopLength:winLength:window:center:length:)`` divides
/// its overlap-added frames by.
final class ISTFTTests: XCTestCase {

    private func noise(_ count: Int, seed: UInt32 = 12345) -> [Float] {
        var state = seed
        return (0..<count).map { _ in
            state = state &* 1_664_525 &+ 1_013_904_223
            return Float(Int32(bitPattern: state) >> 8) / 8_388_608
        }
    }

    /// The largest difference between two signals of the same length.
    ///
    /// A sample that is not a number makes the result one, and signals of different
    /// lengths are infinitely far apart, so that neither passes a comparison.
    private func largestDifference(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count else { return .infinity }
        var largest: Float = 0
        for (x, y) in zip(a, b) {
            let difference = abs(x - y)
            guard !difference.isNaN else { return .nan }
            largest = max(largest, difference)
        }
        return largest
    }

    /// A signal through the STFT and back, with `window` both ways.
    private func roundTrip(_ signal: [Float], window: MLXArray) -> [Float] {
        let (real, imag) = stft(MLXArray(signal), nFFT: 512, hopLength: 128, window: window, center: true)
        let output = istft(
            real: real, imag: imag, nFFT: 512, hopLength: 128, window: window, center: true,
            length: signal.count)
        return output.squeezed(axis: 0).asArray(Float.self)
    }

    /// The squared window summed over the frames that cover each sample, in `Double`
    /// and frame by frame.
    private func sumOverFrames(_ window: [Float], frames: Int, hop: Int) -> [Float] {
        var sum = [Double](repeating: 0, count: (frames - 1) * hop + window.count)
        for frame in 0..<frames {
            for (offset, value) in window.enumerated() {
                sum[frame * hop + offset] += Double(value) * Double(value)
            }
        }
        return sum.map { Float($0) }
    }

    /// The normalization is built from its first frames and one hop repeated. It is
    /// the sum over every frame all the same: with a hop that divides the frame, one
    /// that does not, one as long as the frame and one longer, and with fewer frames
    /// than overlap, exactly as many, and many more.
    func testNormalizationIsTheSumOverEveryFrame() {
        let shapes: [(frame: Int, hop: Int)] = [(1920, 384), (400, 160), (16, 5), (8, 8), (8, 11), (512, 128)]
        for (frame, hop) in shapes {
            let windows: [(String, MLXArray)] = [
                ("Hann", createHannWindow(frame)),
                ("Hamming", createHammingWindow(frame, periodic: false)),
            ]
            let overlapping = (frame + hop - 1) / hop
            for (name, window) in windows {
                let values = window.asArray(Float.self)
                for frames in [1, 2, overlapping, overlapping + 1, overlapping + 2, 3 * overlapping + 1, 97] {
                    let normalization = overlapNormalization(
                        windowSquared: window * window, numFrames: frames, hopLength: hop
                    ).asArray(Float.self)
                    let expected = sumOverFrames(values, frames: frames, hop: hop)
                    let difference = largestDifference(normalization, expected)
                    XCTAssertLessThan(difference, 1e-5, "\(name), frame \(frame), hop \(hop), \(frames) frames")
                }
            }
        }
    }

    func testHammingWindowWithLeadingSingletonDimensions() {
        let signal = noise(4096)
        let window = createHammingWindow(512)
        for shape in [[1, 512], [1, 1, 512]] {
            let output = roundTrip(signal, window: window.reshaped(shape))
            XCTAssertLessThan(largestDifference(output, signal), 1e-4, "Window shape \(shape)")
        }
    }

    /// A window is divided by its own sum, whatever window of the same size the
    /// process used before it.
    ///
    /// The sum used to be kept under the frame count, the hop and the frame length.
    /// A Hamming window after a Hann window of the same size was divided by the Hann
    /// window's sum, and the signal came back about 1.06 times too large.
    func testEachWindowIsDividedByItsOwnSum() {
        let signal = noise(4096)
        let windows: [(String, MLXArray)] = [
            ("Hann", createHannWindow(512)),
            ("Hamming", createHammingWindow(512)),
            ("Hann again", createHannWindow(512)),
        ]
        for (name, window) in windows {
            let difference = largestDifference(roundTrip(signal, window: window), signal)
            XCTAssertLessThan(difference, 1e-4, name)
        }
    }
}
