#!/bin/zsh
# ./fetch.sh [QUANT]   default UD-IQ4_XS (4-bit, file 1 = 20.5 GB + 11.5 GB n-gram table). Also: UD-Q4_K_M (23.7 GB file 1, slower on 16 GB)
# ./fetch.sh dflash    optional DFlash2 drafter (0.24 GB), only needed for SPEC=dflash2
# Needs: pip install -U "huggingface_hub[cli]"
set -e
cd "$(dirname $0)"; mkdir -p models
Q=${1:-UD-IQ4_XS}
if [[ $Q == dflash ]]; then
  hf download unsloth/Qwen4-35B-A3B-GGUF MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf --local-dir models
  mkdir -p models/UD-IQ4_XS && mv models/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf models/UD-IQ4_XS/ && rmdir models/MTP 2>/dev/null || true
  exit
fi
hf download unsloth/Qwen4-35B-A3B-GGUF --include "$Q/*" --local-dir models
