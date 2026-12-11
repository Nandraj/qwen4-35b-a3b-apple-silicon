#!/bin/zsh
# Builds the vendored llama.cpp (./llama.cpp) with Metal. No network needed.
set -e
cd "$(dirname $0)/llama.cpp"
cmake -B build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build -j --target llama-cli llama-server
echo "built. next: ./fetch.sh  then  ./run.sh serve"
