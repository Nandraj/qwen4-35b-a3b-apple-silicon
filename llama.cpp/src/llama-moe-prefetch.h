#pragma once
// Speculative MoE expert prefetch for models whose routed experts live in mmap'd host memory
// (e.g. --cpu-moe on a machine with less RAM than the model).
//
// The graph computes a cheap "peek" of each layer's router *before* the layer's attention runs
// (see qwen4exp.cpp); the eval callback reads the predicted expert ids and worker threads fault the
// predicted experts' pages in from the SSD while attention computes. The real routing is untouched,
// so output is bit-identical with or without prefetch: only I/O timing changes.
//
// env: LLAMA_MOE_PREFETCH=1        enable
//      LLAMA_MOE_PREFETCH_EXTRA=N  prefetch top-(k+N) predicted experts (default 4)
//      LLAMA_MOE_PREFETCH_THREADS=N I/O threads (default 4)
//      LLAMA_MOE_PREFETCH_STATS=1  print predictor hit rate + prefetch volume

#include "ggml.h"
#include "ggml-backend.h"

bool llama_moe_prefetch_enabled();
int  llama_moe_prefetch_extra();
bool llama_moe_prefetch_stats();

// remember where layer il's expert tensors live (nullptr entries are ignored)
void llama_moe_prefetch_register(int il, ggml_tensor * a, ggml_tensor * b, ggml_tensor * c, ggml_tensor * d);

// ggml_backend_sched_eval_callback
bool llama_moe_prefetch_cb(struct ggml_tensor * t, bool ask, void * user_data);
