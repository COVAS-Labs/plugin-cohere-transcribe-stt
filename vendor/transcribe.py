"""Transcribe a local mono 16 kHz audio file with an unpacked ONNX bundle.

Adapted from whisperian's reference implementation for COVAS:NEXT with
NumPy feature extraction and a text decoder for the bundled vocabulary.
"""

import argparse
from itertools import groupby
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort


class TokenDecoder:
    """Apply the Nano tokenizer's Replace, ByteFallback, Fuse and Strip steps."""

    def __init__(self, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.special = {token["id"] for token in data["added_tokens"] if token["special"]}
        self.pieces = {}
        for piece, token_id in data["model"]["vocab"].items():
            if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
                self.pieces[token_id] = int(piece[3:5], 16)
            else:
                self.pieces[token_id] = piece.replace("▁", " ")

    def decode(self, ids, skip_special_tokens=True):
        pieces = (self.pieces[i] for i in ids if not skip_special_tokens or i not in self.special)
        text = []
        for is_byte, group in groupby(pieces, key=lambda piece: isinstance(piece, int)):
            if not is_byte:
                text.extend(group)
                continue
            # A character can span multiple tokens. ByteFallback replaces every
            # byte in an invalid run, including any otherwise valid prefix.
            raw = bytes(group)
            try:
                text.append(raw.decode("utf-8"))
            except UnicodeDecodeError:
                text.append("\ufffd" * len(raw))
        return "".join(text).removeprefix(" ")


def canonical(name):
    return name.removeprefix("input.").removeprefix("output.")


def run(session, values):
    outputs = session.run(None, {item.name: values[canonical(item.name)] for item in session.get_inputs()})
    return {canonical(item.name): value for item, value in zip(session.get_outputs(), outputs)}


def features(audio, tables, config):
    waveform = np.array(audio, dtype=np.float32, copy=True)
    count = len(waveform)
    hop = config["hop_size"]
    valid_frames = count // hop
    if valid_frames < 2:
        raise ValueError("Audio must contain at least two feature frames (20 ms).")
    generator = np.random.default_rng(count)
    waveform += config["dither"] * generator.standard_normal(count, dtype=np.float32)
    waveform[1:] -= config["preemphasis"] * waveform[:-1]

    # Center both the waveform frames and the shorter analysis window as in
    # the reference STFT. The bundle stores the window followed by mel filters.
    fft_size, window_size = config["fft_size"], config["window_size"]
    padded = np.pad(waveform, fft_size // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, fft_size)[::hop]
    window = np.pad(tables[:window_size], (fft_size - window_size) // 2)
    mel = tables[window_size:].reshape(config["feature_bins"], -1)
    spectrum = np.fft.rfft(frames * window, axis=1)
    power = (spectrum.real ** 2 + spectrum.imag ** 2).astype(np.float32, copy=False)
    values = np.log(mel @ power.T + np.float32(2 ** -24)).T

    # Keep the final padded frame for the encoder, excluding it from the
    # per-bin mean and sample variance.
    valid = values[:valid_frames]
    valid -= valid.mean(axis=0)
    valid /= np.sqrt((valid ** 2).sum(axis=0) / (valid_frames - 1)) + 1e-5
    values[valid_frames:] = 0
    mask = np.arange(len(values)) < valid_frames
    return {"input_features": values[None], "attention_mask": mask[None]}


def chunks(audio, config):
    start = 0
    maximum = config["max_chunk_samples"]
    window = config["energy_window_samples"]
    while start < len(audio):
        end = min(start + maximum, len(audio))
        if end < len(audio):
            search_start = max(start, end - config["boundary_search_samples"])
            candidates = range(search_start, end - window, window)
            end = min(candidates, key=lambda offset: float(np.mean(audio[offset:offset + window] ** 2)),
                      default=(search_start + end) // 2)
        yield audio[start:end]
        start = end


def transcribe_chunk(audio, config, tables, sessions, tokenizer, language, mode, aligner=None, offset=0.0):
    encoder, initializer, decoder = sessions[:3]
    inputs = features(audio, tables, config)
    encoded = run(encoder, inputs)
    mask = encoded["attention_mask"]
    cache = run(initializer, {"encoder_outputs.last_hidden_state": encoded["last_hidden_state"],
                              "encoder_outputs.attention_mask": mask})
    alignment = None
    if aligner is not None:
        alignment = run(sessions[3], {**inputs, "timestamp_hidden": encoded["timestamp_hidden"],
                                      "boundary_hidden": encoded["boundary_hidden"]})
    del encoded
    prompt = config["prompts"][language][mode]
    if "position_ids" in {item.name for item in decoder.get_inputs()}:
        generated = decode_merged(decoder, cache, mask, prompt, config)
    else:
        generated = decode_single_token(decoder, cache, mask, prompt, config)
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    words, warning = aligner.align(text, language, alignment, int(inputs["attention_mask"].sum()), offset) if aligner else ([], None)
    return text, words, warning


def decode_merged(decoder, cache, mask, prompt, config):
    values = dict(cache, cross_bias=np.where(mask[:, None, None, :], np.float32(0), np.float32(-1e4)))
    for item in decoder.get_inputs():
        if item.name.startswith("past_key_values."):
            values[item.name] = np.empty((1, int(item.shape[1]), 0, int(item.shape[3])), dtype=np.float32)
    tokens = prompt
    position = 0
    generated = []
    for _ in range(config["max_length"] - len(prompt)):
        values["input_ids"] = np.asarray([tokens], dtype=np.int64)
        values["position_ids"] = np.arange(position, position + len(tokens), dtype=np.int64)[None]
        outputs = run(decoder, values)
        token = int(outputs["logits"][0, -1].argmax())
        if token == config["eos_token_id"]:
            break
        generated.append(token)
        position += len(tokens)
        tokens = [token]
        for name, value in outputs.items():
            if name.startswith("present."):
                values["past_key_values." + name.removeprefix("present.")] = value
    else:
        print("Warning: generation reached the token limit before end-of-text.", file=sys.stderr)
    return generated


def decode_single_token(decoder, values, mask, prompt, config):
    values["encoder_outputs.attention_mask"] = mask
    for item in decoder.get_inputs():
        if "self_attention_cache" in item.name:
            # Some exporters encode fixed head dimensions as numeric strings.
            shape = [1, int(item.shape[1]), 0, int(item.shape[3])]
            values[canonical(item.name)] = np.zeros(shape, dtype=np.float32)

    def step(token):
        values["decoder_input_ids"] = np.array([[token]], dtype=np.int64)
        result = run(decoder, values)
        values.update({key: value for key, value in result.items() if key.startswith("cache.")})
        return int(result["logits"].reshape(-1).argmax())

    for token in prompt:
        next_token = step(token)
    generated = []
    for _ in range(config["max_length"] - len(prompt)):
        if next_token == config["eos_token_id"]:
            break
        generated.append(next_token)
        next_token = step(next_token)
    else:
        print("Warning: generation reached the token limit before end-of-text.", file=sys.stderr)
    return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Directory created by unpack.py")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--language", default="auto")
    parser.add_argument("--mode", choices=["clean", "verbatim"], default="verbatim")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timestamps", action="store_true", help="Return JSON with word start and end times in seconds")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    config = json.loads((args.model / "config.json").read_text())["onnx_bundle"]
    if args.language not in config["prompts"]:
        parser.error("--language must be one of: " + ", ".join(config["prompts"]))
    import soundfile as sf  # Only the standalone CLI reads audio files.
    audio, rate = sf.read(args.audio, dtype="float32")
    if rate != config["sample_rate"] or audio.ndim != 1 or len(audio) < 2 * config["hop_size"]:
        parser.error("Provide mono 16 kHz audio, at least 20 ms long.")
    if not np.isfinite(audio).all():
        parser.error("Audio contains non-finite samples")
    ort.disable_telemetry_events()
    sessions = []
    graphs = ["encoder/model.onnx", "cache_init/model.onnx", "decoder/model.onnx"]
    if args.timestamps:
        extra = config.get("word_timestamps", {}).get("files", {})
        if not extra or not all((args.model / name).is_file() for name in extra):
            parser.error("Unpack the timestamp variant with unpack.py --timestamps first.")
        graphs[0] = "encoder/model_with_timestamps.onnx"
        graphs.append("alignment/model.onnx")
    for graph in graphs:
        options = ort.SessionOptions()
        options.intra_op_num_threads = args.threads
        options.inter_op_num_threads = 1
        # CPU measurements favored full graph optimization for Nano.
        # The larger model was evaluated with basic optimization.
        nano = config["source"]["repository"] == "CohereLabs/cohere-transcribe-2.0-nano"
        options.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_ALL if nano
                                            else ort.GraphOptimizationLevel.ORT_ENABLE_BASIC)
        options.enable_cpu_mem_arena = graph == "decoder/model.onnx"
        sessions.append(ort.InferenceSession(str(args.model / graph), options,
                                            providers=["CPUExecutionProvider"]))
    tables = np.fromfile(args.model / "frontend.f32", dtype="<f4")
    aligner = None
    if args.timestamps:
        # Optional upstream alignment needs a full tokenizer to re-encode text.
        from tokenizers import Tokenizer
        from word_timestamps import WordAligner
        tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
        settings = json.loads((args.model / "processor_config.json").read_text())
        aligner = WordAligner(args.model, tokenizer, settings)
    else:
        tokenizer = TokenDecoder(args.model / "tokenizer.json")
    texts, words, warnings = [], [], []
    offset_samples = 0
    for chunk in chunks(audio, config):
        text, timed, warning = transcribe_chunk(chunk, config, tables, sessions, tokenizer, args.language,
                                                args.mode, aligner, offset_samples / rate)
        if text:
            texts.append(text)
        words.extend(timed)
        if warning:
            warnings.append({"offset": offset_samples / rate, "message": warning})
        offset_samples += len(chunk)
    text = " ".join(texts)
    if args.timestamps:
        result = {"text": text, "words": words}
        if warnings:
            result["warnings"] = warnings
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(text)


if __name__ == "__main__":
    main()
