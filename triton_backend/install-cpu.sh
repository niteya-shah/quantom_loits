#!/usr/bin/env bash
set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SITE="${1:?Usage: install-cpu.sh <instinct|pinwheel>}"
case "$SITE" in instinct|pinwheel) ;; *) echo "Unsupported CPU site: $SITE" >&2; exit 2 ;; esac
source "$ROOT/toolchains.lock"
REF="$TRITON_CPU_REF"
[[ "$REF" =~ ^[[:xdigit:]]{40}$ ]] || { echo "Invalid Triton CPU commit." >&2; exit 2; }
PREFIX="$ROOT/.envs/$SITE/triton-cpu"
[[ ! -e "$PREFIX" ]] || { echo "Environment already exists: $PREFIX" >&2; exit 2; }
TORCH_VERSION="${TORCH_VERSION:-2.13.0}"
JOBS="${MAX_JOBS:-16}"

mkdir -p "$(dirname "$PREFIX")"
eval "$(micromamba shell hook --shell bash)"

packages=(
    python=3.12 pip setuptools wheel
    cmake ninja git pkg-config
    gcc_linux-64=13 gxx_linux-64=13
    zlib libxml2-devel pytest matplotlib
)

micromamba create -y -p "$PREFIX" -c conda-forge "${packages[@]}"
micromamba activate "$PREFIX"

export PYTHONNOUSERSITE=1
export TRITON_DEFAULT_BACKEND=cpu
export TRITON_HOME="$CONDA_PREFIX/.triton"
export TRITON_CACHE_DIR="$TRITON_HOME/cache"
export MAX_JOBS="$JOBS"

SOURCE="$CONDA_PREFIX/triton-cpu"
git clone --no-checkout https://github.com/triton-lang/triton-cpu.git "$SOURCE"
git -C "$SOURCE" fetch origin "$REF"
git -C "$SOURCE" checkout --detach FETCH_HEAD
[[ "$(git -C "$SOURCE" rev-parse HEAD)" == "$REF" ]]
git -C "$SOURCE" submodule update --init --recursive
cd "$SOURCE"

python -m pip install -r python/requirements.txt \
    -r python/test-requirements.txt \
    -r python/tutorials/requirements.txt
python -m pip install "torch==$TORCH_VERSION" \
    --index-url https://download.pytorch.org/whl/cpu

ZLIB_CMAKE="$CONDA_PREFIX/triton-find-zlib.cmake"
cat > "$ZLIB_CMAKE" <<'CMAKE'
if(NOT TARGET ZLIB::ZLIB)
    find_package(ZLIB REQUIRED)
endif()
CMAKE

export TRITON_APPEND_CMAKE_ARGS="\
-DCMAKE_PREFIX_PATH=$CONDA_PREFIX \
-DZLIB_ROOT=$CONDA_PREFIX \
-DZLIB_INCLUDE_DIR=$CONDA_PREFIX/include \
-DZLIB_LIBRARY=$CONDA_PREFIX/lib/libz.so \
-DCMAKE_PROJECT_INCLUDE=$ZLIB_CMAKE"

bash "$ROOT/triton_backend/run-cpu.sh" python -m pip install -e . --no-build-isolation

git rev-parse HEAD > "$CONDA_PREFIX/triton-cpu-commit.txt"
micromamba list --explicit > "$CONDA_PREFIX/triton-cpu-conda-lock.txt"
python -m pip freeze > "$CONDA_PREFIX/triton-cpu-pip-freeze.txt"
python -m pip check

bash "$ROOT/triton_backend/run-cpu.sh" python -c 'import triton; assert triton.runtime.driver.active.get_current_target().backend == "cpu"'
