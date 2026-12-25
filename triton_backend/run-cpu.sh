#!/usr/bin/env bash
set -e

: "${CONDA_PREFIX:?Activate the Triton CPU environment}"
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
[[ -x "$CC" && -x "$CXX" ]] || { echo "Conda compilers missing in $CONDA_PREFIX" >&2; exit 2; }

assembler="$("$CC" -print-prog-name=as)"
if [[ "$assembler" != /* ]]; then
    assembler="$(command -v "$assembler")"
fi
case "$(realpath "$assembler")" in
    "$(realpath "$CONDA_PREFIX")"/*) ;;
    *) echo "Non-Conda assembler: $assembler" >&2; exit 2 ;;
esac

export PYTHONNOUSERSITE=1
export TRITON_HOME="$CONDA_PREFIX/.triton"
export TRITON_CACHE_DIR="$TRITON_HOME/cache"
export TRITON_DEFAULT_BACKEND=cpu
exec "$@"
