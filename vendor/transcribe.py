"""Transcribe a local mono 16 kHz audio file with an unpacked ONNX bundle."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from tokenizers import Tokenizer


def canonical(name):
    return name.removeprefix("input.").removeprefix("output.")


def run(session, values):
    outputs = session.run(None, {item.name: values[canonical(item.name)] for item in session.get_inputs()})
    return {canonical(item.name): value for item, value in zip(session.get_outputs(), outputs)}


def features(audio, tables, config):
    waveform = torch.from_numpy(np.array(audio, dtype=np.float32, copy=True)).unsqueeze(0)
    count = waveform.shape[1]
    valid_frames = count // config["hop_size"]
    if valid_frames < 2:
        raise ValueError("Audio must contain at least two feature frames (20 ms).")
    generator = torch.Generator().manual_seed(count)
    waveform += config["dither"] * torch.randn(count, generator=generator)
    waveform = torch.cat((waveform[:, :1], waveform[:, 1:] - config["preemphasis"] * waveform[:, :-1]), dim=1)
    window_size = config["window_size"]
    window = torch.from_numpy(tables[:window_size])
    mel = torch.from_numpy(tables[window_size:].reshape(config["feature_bins"], -1))
    spectrum = torch.stft(waveform, config["fft_size"], hop_length=config["hop_size"],
                          win_length=window_size, window=window, return_complex=True, pad_mode="constant")
    magnitude = torch.sqrt(torch.view_as_real(spectrum).square().sum(-1))
    values = torch.log(mel @ magnitude.square() + 2 ** -24).permute(0, 2, 1)
    mask = torch.arange(values.shape[1])[None, :] < valid_frames
    masked = values * mask.unsqueeze(-1)
    mean = masked.sum(dim=1, keepdim=True) / valid_frames
    variance = ((masked - mean).square() * mask.unsqueeze(-1)).sum(dim=1, keepdim=True) / (valid_frames - 1)
    values = (values - mean) / (torch.sqrt(variance) + 1e-5)
    values *= mask.unsqueeze(-1)
    return {"input_features": values.numpy(), "attention_mask": mask.numpy()}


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
    audio, rate = sf.read(args.audio, dtype="float32")
    if rate != config["sample_rate"] or audio.ndim != 1 or len(audio) < 2 * config["hop_size"]:
        parser.error("Provide mono 16 kHz audio, at least 20 ms long.")
    if not np.isfinite(audio).all():
        parser.error("Audio contains non-finite samples")
    torch.set_num_threads(args.threads)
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
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    tables = np.fromfile(args.model / "frontend.f32", dtype="<f4")
    aligner = None
    if args.timestamps:
        from word_timestamps import WordAligner
        settings = json.loads((args.model / "processor_config.json").read_text())
        aligner = WordAligner(args.model, tokenizer, settings)
    texts, words, warnings = [], [], []
    offset_samples = 0
    with torch.inference_mode():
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
