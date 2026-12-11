# Qwen4-35B-A3B on a 16 GB Mac, ~26 tok/s (4-bit, nothing dropped)

Runs the 35B-parameter MoE [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) at 4-bit (Unsloth `UD-IQ4_XS`)
on a 16 GB Apple-silicon Mac using [llama.cpp](https://github.com/ggml-org/llama.cpp) (Metal), with a tuned launcher.
The model file (20.5 GB) is larger than RAM; experts are paged from SSD and the hot ones are cached on the GPU.

## Quick start (macOS, Apple silicon, ~35 GB free disk)
```bash
brew install cmake                       # plus Xcode command line tools
pip install -U "huggingface_hub[cli]"    # provides `hf`
./setup.sh      # builds the vendored ./llama.cpp with Metal (no network needed)
./fetch.sh      # downloads ~32 GB of model files into ./models   (./fetch.sh dflash for the optional drafter)
./run.sh serve  # OpenAI-compatible API + web UI on http://127.0.0.1:8080
```
Options (env vars): `PORT`, `HOST_ADDR` (0.0.0.0 to expose on the network), `API_KEY` (optional auth), `ALIAS` (model name shown to API clients), `NP` (parallel request slots, default 1), `CTX` (context tokens, default 32768),
`CACHE` (GPU expert cache MiB), `SPEC=mtp|dflash2|none`. Modes: `./run.sh chat | serve | bench`.
Example: `API_KEY=$(openssl rand -hex 24) HOST_ADDR=0.0.0.0 PORT=9000 CTX=65536 ./run.sh serve`

Numbers below were measured on one 16 GB Apple-silicon machine; yours will differ. Treat them as a guide, not a guarantee.

## Files downloaded (exact links, for future reference)
`./fetch.sh` and `./fetch.sh dflash` fetch these into `models/UD-IQ4_XS/`. You can also download them by hand (keep both GGUF parts in the same folder).

| File | Size (bytes) | Direct link |
|---|---|---|
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (weights, 20.5 GB) | 20516282464 | https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf |
| `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` (n-gram table read from SSD, 11.5 GB) | 11520258240 | https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf |
| `dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (optional DFlash2 drafter, 0.24 GB) | 240357440 | https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf |

Check a download: `ls -l models/UD-IQ4_XS/` should show the byte sizes above. MTP needs no extra file (it is built into file 1).

Where they come from:
- Original model: https://huggingface.co/Qwen/Qwen4-35B-A3B (Apache-2.0)
- GGUF quantizations (Unsloth): https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS
- DFlash / MTP drafters: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/MTP
- Other quants, e.g. lower-bit builds for less RAM (not tested here): https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF
- llama.cpp commit vendored in `llama.cpp/`: https://github.com/ggml-org/llama.cpp/commit/e43fe3ba5c48839c749b328a44ea35cd85ce93df

## Measured on this machine (16 GB, greedy, 128-200 tokens, warm page cache)
| config | generation tok/s |
|---|---|
| `--cpu-moe` (experts on CPU, default repack)            | ~9.5  |
| + `--no-repack`                                          | 11.4  |
| + `--moe-cache-mib 7000-8500` (hot experts run on GPU)   | 17.6-19.6 |
| + built-in MTP, 3 drafts (default)                       | **25.7-26.3** |
| DFlash2 instead of MTP                                   | 24.1 |
| cache 9500 MiB (too big: memory pressure)                | 13.2 |

## Context length (measured, MTP on, ~5k-token prompt in the window)
Full-attention KV is only 10 of 40 layers: 640 MiB @32k, 1.3 GiB @64k, 2.5 GiB @128k (+63 MiB fixed linear-attn state).
| `CTX=` | auto expert cache | generation tok/s | prompt tok/s |
|---|---|---|---|
| 32768 (default) | 7500 MiB | 22.9 | 137 |
| 65536 | 6000 | 22.0 | 212 |
| 131072 | 4500 | 18-19 | 150-217 |
Do not pair 128k with a 7500 cache: the GPU runs out of memory and crashes. Not tested: a *fully filled* 64k/128k context (prefill of 100k tokens takes ~10 min at ~150 t/s).

## What mattered (found by profiling, not guessing)
1. Steady state reads only ~25 MiB/token from SSD (~98% page-cache hits): **SSD was never the bottleneck**; CPU expert matmuls were (89% of decode time, GPU idle at 4%).
2. Q4_K tensors were being repacked into an anonymous RAM copy (CPU_REPACK): wasted ~5 GB of your 16 and silently blocked llama.cpp's GPU expert cache. `--no-repack` fixes both.
3. With the GPU expert cache on, MTP speculation pays off (+45%); drafts cost little because hot experts are cached.

## Accuracy
MTP output is identical to the same config without MTP (greedy). The GPU-expert path rounds differently from the old CPU path, so greedy text diverges after ~40 tokens (both coherent); that is float noise, not quantization change. Same 4-bit weights throughout.

## Tried and dropped: speculative expert prefetch (patches/moe-prefetch.patch)
Peeks each layer's router before attention and pre-faults predicted experts. Predictor is good (86-89% of real experts in predicted top-12) but it gave **no speedup** (SSD isn't the limit) and **segfaults when combined with --moe-cache-mib**. Kept off (LLAMA_MOE_PREFETCH=0), unfixed; do not enable.
