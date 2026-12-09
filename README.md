# Cohere Transcribe 2 Nano STT for COVAS:NEXT

Local CPU speech recognition using the quantized [whisperian ONNX bundle](https://huggingface.co/whisperian/cohere-transcribe-2.0-nano-onnx) of Cohere Transcribe 2 Nano. No cloud API or GPU is required. Supports automatic language detection and Arabic, German, Greek, English, Spanish, French, Italian, Japanese, Korean, Dutch, Polish, Portuguese, Vietnamese and Chinese.

Select **Cohere Transcribe 2 Nano (Local)** as the STT provider. Settings include language, verbatim / clean transcription, and ONNX CPU threads. Verbatim retains spoken disfluencies; clean removes them. Recognition uses greedy decoding and the upstream long-audio chunking. Model creation starts a daemon thread that loads the model and transcribes 100 ms of silence, matching Parakeet’s background warmup. Incoming transcription waits for any ongoing warmup and reuses the loaded model. Warmup failures are logged as warnings; transcription can retry model initialization. Requests on the same instance are serialized.

## Setup

Requires Python 3.12+ for COVAS:NEXT (the underlying model supports 3.11+).

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install huggingface_hub
python scripts/download_model.py
PYTHON_BIN="$PWD/.venv/bin/python" ./pack.sh
```

On Windows, activate the environment and run `./pack.ps1` instead. Install `dist/cohere-transcribe-stt.zip` in COVAS:NEXT. Build on the target OS and architecture using the same Python minor version as the host; dependency wheels are platform-specific. The local package was built for macOS arm64, Python 3.12. Packaging compresses model weights and excludes dependency tests, PyTorch C++ headers/CMake configuration, and unused PocketSphinx language assets. Model weights and runtime libraries remain unchanged. Dependencies include PyTorch for the reference audio frontend; neural inference runs exclusively in ONNX Runtime. No timestamps are bundled.

The downloader pins revision `0f160e8363f4febc59b4d8524a12239995f25b5f`, excludes timestamp assets, verifies packed and restored SHA-256 values, and unpacks approximately 468 MiB into `model/`. It refuses to overwrite an existing model directory. Model downloads and packaging require network access; transcription is offline. `model/source.json` records provenance. `vendor/` contains the reference inference and unpacking code plus its Apache 2.0 license and attribution. Model and runtime source: whisperian / Cohere Labs / Masterx; see `vendor/NOTICE.md`.

Download the matching OS and architecture ZIP from [Releases](https://github.com/COVAS-Labs/plugin-cohere-transcribe-stt/releases). Extract it into its own folder under the COVAS:NEXT plugins directory, then select the provider in Advanced → STT Settings. The plugin folder name must not contain dots: use `cohere-transcribe-stt` or retain the release filename with hyphens between version numbers. Release builds use Python 3.12 for Linux, Windows and macOS.

The macOS arm64 Python 3.12 ZIP is approximately **475 MB (453 MiB)** after packaging cleanup. All eight model file checksums and isolated transcription from the extracted archive have been verified.

## CPU default and validation

Default: **4 ONNX threads**. The earlier Apple M5 (10 cores) benchmark favored 3 threads by a small margin; the default is now explicitly 4. Across 20 warm repeats with automatic language detection, the 1.50-second command took a median 43.3 ms and the 6.29-second command 121.2 ms. The full sweep covered 1, 2, 3, 4, 5, 6, 8 and 10 threads. Differences among 3–10 threads were small. This is a local synthetic English command benchmark, not an accuracy or multilingual evaluation. Real recordings and competing workloads can change the best setting. PyTorch frontend thread settings are left unchanged to avoid changing host-wide settings.

See `benchmarks/README.md` and the raw JSON measurements for methodology and results. Model loading is excluded from warm timings but recorded in JSON.

```sh
pip install pytest soundfile
python -m pytest -q
python scripts/smoke_package.py
python scripts/benchmark.py --audio benchmarks/short.wav benchmarks/commands.wav --repeats 20 --output benchmarks/cpu-auto.json
```
