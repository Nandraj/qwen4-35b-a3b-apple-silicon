#!/bin/zsh
# ./run.sh [chat|serve|bench] [QUANT]      env: ALIAS=<model name for API> NP=1 API_KEY=<optional> HOST_ADDR=127.0.0.1 PORT=8080 CTX=tokens CACHE=<MiB> SPEC=mtp|dflash2|none SPEC_N=3
MODE=${1:-chat}; Q=${2:-UD-IQ4_XS}; H=$(cd $(dirname $0); pwd)
M=$H/models/$Q/Qwen4-35B-A3B-$Q-00001-of-00002.gguf; B=$H/llama.cpp/build/bin
CTX=${CTX:-32768}
# GPU expert cache vs context: KV costs ~20 KiB/token and unified memory is shared, so a bigger context needs a smaller cache.
# Measured on 16 GB: 32k->7500 (22.9 t/s), 64k->6000 (22.0), 128k->4500 (18-19). 128k with 7500 = GPU out-of-memory crash.
if   (( CTX <= 32768 )); then DEF=7500; elif (( CTX <= 65536 )); then DEF=6000; else DEF=4500; fi
CACHE=${CACHE:-$DEF}
SPEC=${SPEC:-mtp}; N=${SPEC_N:-3}
case $SPEC in
  mtp)     SPECARGS=(--spec-type draft-mtp --spec-draft-n-max $N) ;;
  dflash2) SPECARGS=(--spec-type draft-dflash2 --spec-draft-n-max $N -md $H/models/$Q/dflash-Qwen4-35B-A3B-Q4_K_M.gguf) ;;
  *)       SPECARGS=() ;;
esac
export LLAMA_MOE_PREFETCH=${LLAMA_MOE_PREFETCH:-0}   # experimental, off: no gain once experts run on GPU (see README)
# --cpu-moe + --no-repack : experts stay in mmap'd host memory (paged by macOS), NOT copied into a repacked RAM buffer
# --moe-cache-mib         : hottest experts cached in a GPU buffer, so most expert matmuls run on Metal not on the CPU cores
# -ot per_layer_token_embd=CPU : the n-gram table is looked up on the CPU straight from the SSD
COMMON=(-m $M -ngl 99 --cpu-moe --no-repack --moe-cache-mib $CACHE -ot per_layer_token_embd=CPU -fa on -c $CTX -t 6 --jinja "${SPECARGS[@]}")
case $MODE in
  chat)  exec $B/llama-cli $COMMON --temp 0.7 --top-p 0.8 --top-k 20 ;;
  serve) KEYARGS=(); [[ -n $API_KEY ]] && KEYARGS=(--api-key $API_KEY)   # optional
         [[ -n $ALIAS ]] && KEYARGS+=(--alias $ALIAS)                      # optional: model name clients see/use
         KEYARGS+=(-np ${NP:-1})                                           # parallel slots; 1 = single user (default)
         exec $B/llama-server $COMMON --host ${HOST_ADDR:-127.0.0.1} --port ${PORT:-8080} "${KEYARGS[@]}" ;;
  bench) exec $B/llama-cli $COMMON --temp 0 -st -p "Write a Python function that merges two sorted lists, with explanation." -n 200 </dev/null 2>&1 | grep -E "Prompt:|rror" ;;
esac
