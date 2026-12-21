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

On Windows, activate the environment and run `./pack.ps1` instead. Build on the target OS and architecture using the same Python minor version as the host. Both pack scripts rebuild `dist/` and `deps/` from scratch and include the full dependency tree. Unix uses `zip -9` to create `dist/cohere-transcribe-stt.zip`. Windows uses `Compress-Archive -CompressionLevel Fastest` to create `dist/cohere-transcribe-sttPlugin.zip`.

The downloader pins revision `0f160e8363f4febc59b4d8524a12239995f25b5f`, excludes timestamp assets, verifies packed and restored SHA-256 values, and unpacks approximately 468 MiB into `model/`. It refuses to overwrite an existing model directory. Model downloads and packaging require network access. Transcription is offline. `model/source.json` records provenance. `vendor/` contains the adapted inference code, the original unpacking code, the Apache 2.0 license and [attribution](vendor/NOTICE.md).

Download the matching OS and architecture ZIP from [Releases](https://github.com/COVAS-Labs/plugin-cohere-transcribe-stt/releases). Extract it into its own folder under the COVAS:NEXT plugins directory, then select the provider in Advanced → STT Settings. The plugin folder name must not contain dots: use `cohere-transcribe-stt` or retain the release filename with hyphens between version numbers. Release builds use Python 3.12 for Linux, Windows and macOS. ZIP names omit architecture, matching Parakeet; the current macOS runner produces arm64 builds.

When upgrading manually, replace the old plugin directory so that unused libraries from earlier releases are removed.

## Runtime dependencies

The plugin requires only NumPy, ONNX Runtime and SpeechRecognition as direct dependencies. NumPy computes log-mel features using the window and filters in `frontend.f32`. ONNX Runtime runs the three model graphs on the CPU. A Python decoder reads the pinned `tokenizer.json` vocabulary, including its UTF-8 byte fallback tokens. The plugin no longer bundles PyTorch, `tokenizers` or SoundFile.

The frontend seeds its low-level noise (dither) by sample count. NumPy generates a different noise sequence from PyTorch, so some transcripts can differ slightly from earlier releases.

PocketSphinx is not used by this plugin. SpeechRecognition bundles PocketSphinx language assets for its optional recognizer; these are now included without filtering, matching Parakeet’s packaging.

## CPU default and validation

The default is **up to 4 ONNX threads**, using Parakeet’s `min(4, max(1, cpu_count // 2))` formula. Version-0 settings above 4 threads are migrated down to 4. Subsequent explicit choices are preserved.

The [historical benchmarks](benchmarks/README.md) used the PyTorch frontend. To test the installed runtime and the packaged ZIP, run these commands after packaging.

```sh
pip install pytest
python -m pytest -q
python scripts/smoke_package.py
```

The benchmark and the standalone audio-file CLI in `vendor/transcribe.py` require SoundFile. To measure warm latency on your own CPU, run the following commands.

```sh
pip install soundfile
python scripts/benchmark.py --audio benchmarks/short.wav benchmarks/commands.wav --repeats 20 --output dist/cpu-auto.json
```
