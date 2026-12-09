# Remote CPU benchmarks

Tested 9 December 2026 using v0.1.0, revision `1b9ea71`. CPUExecutionProvider only. The same 1.50 s and 6.29 s synthetic English command clips as the Mac benchmark; automatic language detection and verbatim decoding.

Each thread count runs in a fresh process, with one warmup per clip, then 20 timed repeats per clip. The score is the sum of the two per-clip medians; lower is better. Loading is excluded. Counts run in deterministic shuffled order (seed 42). A second sweep checks neighboring counts. End-to-end timing includes preprocessing, encoder, and autoregressive decoder.

Both hosts used Python 3.12.3, ONNX Runtime 1.32.0, PyTorch 2.15.0+cpu, NumPy 2.5.5, tokenizers 0.23.3, soundfile 0.14.0. ONNX inter-op threads=1; idle spinning disabled. PyTorch frontend defaults remain unchanged: 8 threads on covaslabs.com, 12 on lucatower. These measure the actual plugin configuration rather than isolating ONNX execution alone.

## Suggested CPU Threads settings

| Host | ONNX threads | Short median | Commands median | Note |
|---|---:|---:|---:|---|
| covaslabs.com | 8 | 92.3 ms | 293.6 ms | Best in both sweeps |
| lucatower | 9 | 64.6 ms | 202.8 ms | 9 won refinement; 8–11 are close; 10 won initial sweep |

The Ryzen optimum is a broad plateau: the winner moved from 10 in the first sweep to 9 in refinement. Treat 8–11 threads as roughly equivalent under this light workload; 9 is a measured candidate, not a statistically established unique optimum. All repeated transcripts were identical within every tested configuration.

These are short synthetic command timings, not an accuracy evaluation or a saturated-server throughput test. Background services were left running. Initial load averages were about 0.34 on covaslabs.com and 1.46 on lucatower. The EPYC system is a KVM VM; its 8 allocated vCPUs do not represent the complete physical processor.

At benchmark time the plugin default was 3 threads for the Apple M5; it was subsequently set to 4. No installed plugin settings or system services were changed on either remote host. Temporary benchmark environments are retained in `/tmp/cohere-stt-benchmark.5Zb7M7/plugin` (covaslabs.com) and `/tmp/cohere-stt-benchmark.1Sjbta/plugin` (lucatower).

## covaslabs.com — AMD EPYC 9634 · 8 vCPUs

| ONNX threads | Initial combined ms | Refined combined ms |
|---:|---:|---:|
| 1 | 842.1 | — |
| 2 | 568.0 | — |
| 3 | 462.0 | — |
| 4 | 432.0 | — |
| 5 | 397.0 | 411.1 |
| 6 | 391.8 | 420.8 |
| 7 | — | 395.9 |
| 8 | 381.7 | 385.9 |

Raw samples, model loading times, and transcripts are in the corresponding `*-cpu.json` and `*-refined.json` files. Hardware and runtime versions are in `*-host.json`.

## lucatower — Ryzen 9 5900X · 12 cores / 24 threads

| ONNX threads | Initial combined ms | Refined combined ms |
|---:|---:|---:|
| 1 | 752.7 | — |
| 2 | 459.5 | — |
| 3 | 363.4 | — |
| 4 | 316.4 | — |
| 5 | 299.7 | — |
| 6 | 283.4 | — |
| 7 | — | 282.5 |
| 8 | 273.9 | 269.0 |
| 9 | — | 267.4 |
| 10 | 264.9 | 276.8 |
| 11 | — | 269.1 |
| 12 | 281.7 | 275.8 |
| 16 | 291.3 | — |
| 24 | 560.9 | — |

Raw samples, model loading times, and transcripts are in the corresponding `*-cpu.json` and `*-refined.json` files. Hardware and runtime versions are in `*-host.json`.

