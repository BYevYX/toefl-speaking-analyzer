# TOEFL Speaking Analyzer

A local command-line tool for English speaking practice on Apple Silicon Macs. It transcribes recordings, measures speaking rate and pauses, and estimates pronunciation with [OpenPronounce](https://github.com/OpenPronounce/OpenPronounce). Audio stays on the Mac. No account or API key is required for analysis.

| Mode | Input | What to check |
| --- | --- | --- |
| `single` | One isolated answer, up to 65 seconds | Transcript, speech rate, pauses, pitch and pronunciation |
| `repeat` | Seven prompt and response pairs, or manually marked pairs | Word differences and pronunciation against the recorded speaker |
| `interview` | Four interview responses or manually marked answers | Pace, pauses and free-speech pronunciation for each answer |

## System requirements and model sizes

| Component | Practical minimum for the default setup |
| --- | --- |
| Mac | Apple Silicon (M1 or newer), native arm64 macOS terminal |
| Unified memory | 8 GB estimated, 16 GB recommended when multitasking |
| Free disk space | Allow 8 GB for setup, including dependencies, caches and build files |
| Tools | Python 3.12, Git, CMake, FFmpeg and Xcode Command Line Tools |
| Network | Required for initial downloads. Analysis runs offline. |

Memory and disk figures are planning estimates. The pronunciation process peaked at about **3.65 GB** of resident memory across two runs on an 11-second sample. Longer recordings and other applications can increase total memory use. The lowest supported macOS version and RAM configuration have not been tested.

| Default model | Purpose | Weight file size |
| --- | --- | ---: |
| Whisper small.en | Transcription | 487.6 MB |
| Silero VAD 6.2 | Speech and pause detection | 0.89 MB |
| Wav2Vec2 large-960h | Word recognition | 1.262 GB |
| Wav2Vec2 LV-60 espeak CV-FT | Phoneme recognition | 1.264 GB |
| **Total** | **Default model weights only** | **3.014 GB** |

Sizes use decimal units and exclude optional MLX weights, cached copies and software. Models load on demand. No background service keeps them in memory.

## Set up on macOS

Use a native arm64 terminal, Xcode Command Line Tools and [Homebrew](https://brew.sh/). Install the command line tools with `xcode-select --install` if needed. Then run the following commands.

```sh
brew install python@3.12 cmake ffmpeg
git clone https://github.com/BYevYX/toefl-speaking-analyzer.git
cd toefl-speaking-analyzer
zsh setup.sh
```

Setup creates a Python environment under `runtime/pron`, builds [whisper.cpp](https://github.com/ggml-org/whisper.cpp) v1.8.7 and the Silero VAD helper, and downloads missing model files. It tests both pronunciation modes on the sample bundled with whisper.cpp. Allow time for the first download and build. Wait for **Ready**.

Run `zsh setup.sh` again after an interrupted install. To restore just the model files after setup, use `runtime/pron/bin/python download_models.py`. The downloader checks the local cache first and verifies SHA-256 for Whisper and Silero. Keep the build directory in place. If you move the checkout, rebuild the generated runtime in a fresh clone.

## Analyze a recording

```sh
./run --mode single ~/Downloads/answer.wav
./run --mode repeat --scan ~/Downloads/lr1.ogg
./run --mode repeat ~/Downloads/lr1.ogg
./run --mode interview ~/Downloads/interview.m4a
./run --history
```

FFmpeg decodes audio to 16 kHz mono. Use local files shorter than 30 minutes. The command prints a short summary and the path to a JSON report in `reports/`. History shows the latest analysis per distinct recording. Use `--help` for options. The standard installation uses the CPU. The experimental MLX option requires a separately installed mlx-whisper package and a local MLX checkpoint at `runtime/model-q4`.

### Correct the time ranges

Silero detects speech, including the interviewer. It cannot identify who is speaking. Inspect the proposed `windows` and `speech` arrays with `--scan` before relying on automatic splitting. If the report says `manual windows required`, copy the report's full `sha256` into a local JSON file as the key. Use seconds from the start of the source file.

For example, save this as `ranges.json` for two Listen and Repeat items. Each row gives the start and end of the prompt followed by the start and end of the answer.

```json
{
  "REPLACE_WITH_RECORDING_SHA256": [[2, 5, 7, 11], [16, 20, 23, 28]]
}
```

```sh
./run --mode repeat --windows ranges.json ~/Downloads/lr1.ogg
```

For Interview, use two values per row, such as `[[12, 57], [69, 114]]`. Exclude questions. Use ordered, non-overlapping ranges of at most 65 seconds each. The hash prevents applying one file's timings to another.

## Read the results

- `wpm` counts recognized words per minute between the first and last detected speech. `active_wpm` excludes detected gaps. Whisper can miss repetitions or fillers.
- `pauses_start_duration` lists the start and duration of each internal gap in seconds. Pitch percentiles summarize estimated voice frequency in Hz.
- `asr_differences` compares two machine transcripts. Review suspected omissions against the recording.
- `pronunciation.scores` contains model estimates on a 0–100 scale. Unreliable results are withheld. A missing result can indicate a quiet clip or an incomplete installation. These estimates do not convert to official ETS scores.

## Storage and privacy

No background service runs. The CPU pipeline starts separate processes for speech detection, transcription and pronunciation. They release memory on exit. Files remain cached on disk for reuse.

Setup retrieves Whisper small.en, Silero VAD 6.2 and two Wav2Vec2 checkpoints ([words](https://huggingface.co/facebook/wav2vec2-large-960h), [phones](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft)). Each dependency and model has its own license. The repository excludes weights, recordings and reports. Reports contain transcripts and file names. Review them before sharing.

Run the tests after installation with `runtime/pron/bin/python -B test_analyze.py`. This independent practice tool is unaffiliated with ETS.
