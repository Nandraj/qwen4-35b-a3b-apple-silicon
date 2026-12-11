# Vendored llama.cpp

`llama.cpp/` is a snapshot of https://github.com/ggml-org/llama.cpp at commit
`e43fe3ba5c48839c749b328a44ea35cd85ce93df` (2026-12-11), MIT license (see `llama.cpp/LICENSE`).
It is vendored so this project keeps working if upstream changes or removes anything.

Local modifications (also kept as a reviewable diff in `patches/moe-prefetch.patch`, which applies to the commit above):
- `src/llama-moe-prefetch.{h,cpp}` (new), `src/models/qwen4exp.cpp`, `src/llama-context.cpp`, `src/CMakeLists.txt`
- Experimental speculative expert prefetch. **Off by default** (`LLAMA_MOE_PREFETCH=0`); it can segfault together with `--moe-cache-mib`.
- Everything else, including the GPU expert cache (`--moe-cache-mib`), `--no-repack`, MTP and DFlash2, is stock upstream.

To update to a newer llama.cpp: fetch the new snapshot, re-apply `patches/moe-prefetch.patch` (or drop it, the patch is optional),
rebuild with `./setup.sh`, and re-run `./run.sh bench` to check the speeds in the README still hold.
