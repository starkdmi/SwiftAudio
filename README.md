# AudioUtils

A Swift package for audio processing on Apple Silicon, built on MLX.

## Features

- **Core**: Load and save audio files
- **DSP**: STFT, ISTFT, Mel spectrograms, window functions
- **Filters**: Audio filtering and bandwidth operations
- **Utils**: Resampling and normalization

## Requirements

- iOS 16.0+ / macOS 13.3+
- Swift 5.9+

## Installation

Add to your `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/starkdmi/SwiftAudio", from: "1.0.0")
]
```

## Usage

### Load and Save Audio with Resampling

```swift
import AudioUtils

// Load audio, resampled to 16 kHz with a band-limited sinc
let config = AudioLoader.Configuration(targetSampleRate: 16000)
let loader = AudioLoader(config: config)
let audio = try loader.load(from: "input.wav")

// Save processed audio
let saver = AudioSaver(config: .init(sampleRate: 16000))
try saver.save(audio, to: "output.wav")
```

### Matching a Reference Resampler

A model's released pipeline resamples with one specific filter. Two correct
resamplers differ from each other mostly in the top tenth of the band, and a model
fed by another one than its own does not get the input it was trained and tested on.
These reproduce the common ones:

```swift
// torchaudio.transforms.Resample(24000, 16000) with its defaults
let likeTorchaudio = resampleTorchaudio(audio, fromRate: 24000, toRate: 16000)

// ffmpeg -ar 16000, then the 16-bit rounding of a pipeline that reads s16le
let likeFFmpeg = roundedToInt16Scale(resampleFFmpeg(audio, fromRate: 44100, toRate: 16000))

// A Kaiser-windowed sinc by design: .kaiserBest (resampy), .scipyDefault,
// .mlxAudio, or .soxrHQSpecification, which approximates librosa's default
let likeLibrosa = resamplePolyphase(
    audio, fromRate: 48000, toRate: 16000, design: .soxrHQSpecification
)
```

### STFT and ISTFT

```swift
// Compute STFT
let (real, imag) = stft(audio, nFFT: 2048, hopLength: 512)

// Process in frequency domain...

// Reconstruct audio
let reconstructed = istft(real: real, imag: imag, nFFT: 2048, hopLength: 512)
```

### Mel Spectrogram

```swift
let melSpec = try melSpectrogram(
    audio,
    nFFT: 2048,
    numMels: 128,
    samplingRate: 16000,
    hopSize: 512,
    winSize: 2048,
    fmin: 0,
    fmax: 8000
)
```

### Audio Filtering

```swift
// Apply lowpass filter
let filtered = try lowpassFilter(audio, cutoff: 3000, fs: 16000, order: 4)

// Apply highpass filter
let highpassed = try highpassFilter(audio, cutoff: 100, fs: 16000)

// Apply bandpass filter
let bandpassed = try bandpassFilter(
    audio,
    lowCutoff: 300,
    highCutoff: 3400,
    fs: 16000
)
```

## License

Apache 2.0
