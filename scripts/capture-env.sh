#!/usr/bin/env bash
set -e
OUTPUT="${1:?Usage: capture-env.sh <output-directory>}"
mkdir -p "$OUTPUT"
python -m pip freeze > "$OUTPUT/pip-lock.txt"
python -m pip check
printf '%s\n' "${LOADEDMODULES:-}" > "$OUTPUT/modules.txt"
python -c 'import torch; print(torch.__version__); print(torch.__config__.show())' > "$OUTPUT/torch.txt"
for compiler in gcc g++ icpx clang++ nvcc hipcc; do
    if command -v "$compiler" >/dev/null 2>&1; then
        "$compiler" --version > "$OUTPUT/$compiler.txt" 2>&1
    fi
done
