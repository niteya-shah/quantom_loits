#!/usr/bin/env bash
set -e

usage() {
  cat >&2 <<'USAGE'
usage: install-llvm.sh <install-prefix> <targets> <llvm-version>

Build an official released LLVM toolchain for AdaptiveCpp.

<targets> is a comma-separated list containing one or more of:
  cpu   build the X86 target
  cuda  additionally build the NVPTX target
  hip   additionally build the AMDGPU target

The version must name an official LLVM release, e.g. 20.1.8. Source download is
separate from this build step; set LLVM_SOURCE_DIR to a checkout prepared by
setup-cluster-sycl.sh. The build directory is preserved so interrupted Ninja builds resume.

Environment overrides:
  LLVM_WORKDIR          persistent build root; use cluster scratch if desired
  LLVM_SOURCE_DIR       llvm-project checkout prepared by setup-cluster-sycl.sh (required)
  LLVM_REF              pinned source commit (required)
  LLVM_JOBS             parallel build jobs (default: all available cores)
  LLVM_LINK_JOBS        optional LLVM_PARALLEL_LINK_JOBS value
  LLVM_BUILD_TYPE       CMake build type (default: Release)
  LLVM_C_COMPILER       host C compiler (default: gcc from PATH)
  LLVM_CXX_COMPILER     host C++ compiler (default: g++ from PATH)
  LLVM_CMAKE_ARGS       additional whitespace-separated CMake arguments
  LLVM_ALLOW_UNSUPPORTED allow a release outside the LLVM 15--22 window
USAGE
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ $# -ne 3 ]]; then
  usage
  exit 2
fi

PREFIX="$1"
TARGET_SPEC="$2"
VERSION="$3"
REF="${LLVM_REF:?Set LLVM_REF to the pinned commit}"
JOBS="${LLVM_JOBS:-$(nproc)}"
BUILD_TYPE="${LLVM_BUILD_TYPE:-Release}"
WORK_ROOT="${LLVM_WORKDIR:-${TMPDIR:-/tmp}/quantom-llvm-${VERSION}-${USER:-user}}"
SOURCE="${LLVM_SOURCE_DIR:-}"
BUILD="$WORK_ROOT/build"
: "${CONDA_PREFIX:?Activate the site Torch environment}"
CC_BIN="${LLVM_C_COMPILER:-$(command -v gcc || true)}"
CXX_BIN="${LLVM_CXX_COMPILER:-$(command -v g++ || true)}"

[[ -n "$PREFIX" ]] || { echo "install prefix must not be empty" >&2; exit 2; }
[[ -n "$TARGET_SPEC" ]] || { echo "LLVM targets must not be empty" >&2; exit 2; }
[[ -n "$VERSION" ]] || { echo "LLVM version must not be empty" >&2; exit 2; }
LLVM_MAJOR="${VERSION%%.*}"
if [[ ! "$LLVM_MAJOR" =~ ^[0-9]+$ ]]; then
  echo "LLVM version must begin with a numeric major release: $VERSION" >&2
  exit 2
fi
if (( LLVM_MAJOR < 15 || LLVM_MAJOR > 22 )) && [[ "${LLVM_ALLOW_UNSUPPORTED:-0}" != "1" ]]; then
  echo "LLVM $VERSION is outside the supported LLVM 15--22 window." >&2
  echo "Set LLVM_ALLOW_UNSUPPORTED=1 only for an intentional experimental build." >&2
  exit 2
fi
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "LLVM_JOBS must be a positive integer" >&2; exit 2; }
[[ -n "$CC_BIN" && -x "$CC_BIN" ]] || { echo "host C compiler not found; set LLVM_C_COMPILER" >&2; exit 127; }
[[ -n "$CXX_BIN" && -x "$CXX_BIN" ]] || { echo "host C++ compiler not found; set LLVM_CXX_COMPILER" >&2; exit 127; }

for tool in cmake ninja; do
  command -v "$tool" >/dev/null 2>&1 || { echo "required tool not found: $tool" >&2; exit 127; }
done

IFS=',' read -r -a REQUESTED_TARGETS <<< "$TARGET_SPEC"
LLVM_TARGETS=(X86)
for target in "${REQUESTED_TARGETS[@]}"; do
  case "$target" in
    cpu) ;;
    cuda) LLVM_TARGETS+=(NVPTX) ;;
    hip) LLVM_TARGETS+=(AMDGPU) ;;
    *)
      echo "invalid LLVM target '$target'; expected cpu,cuda,hip" >&2
      exit 2
      ;;
  esac
done

UNIQUE_TARGETS=()
for target in "${LLVM_TARGETS[@]}"; do
  seen=0
  for existing in "${UNIQUE_TARGETS[@]:-}"; do
    [[ "$existing" == "$target" ]] && seen=1
  done
  (( seen )) || UNIQUE_TARGETS+=("$target")
done
LLVM_TARGETS_CMAKE="$(IFS=';'; echo "${UNIQUE_TARGETS[*]}")"

[[ -n "$SOURCE" ]] || {
  echo "LLVM_SOURCE_DIR is required for the build step." >&2
  echo "Run the site fetch step first." >&2
  exit 2
}
[[ -f "$SOURCE/llvm/CMakeLists.txt" ]] || {
  echo "LLVM_SOURCE_DIR is not an llvm-project source tree: $SOURCE" >&2
  echo "Run ./sycl/setup-cluster-sycl.sh before building." >&2
  exit 2
}

COMMIT="$(git -C "$SOURCE" rev-parse HEAD)" || exit 2
[[ "$REF" =~ ^[[:xdigit:]]{40}$ && "$COMMIT" == "$REF" ]] || { echo "Expected pinned source $REF, found $COMMIT" >&2; exit 2; }

mkdir -p "$PREFIX" "$BUILD"

if [[ -f "$BUILD/CMakeCache.txt" ]]; then
  echo "Resuming existing LLVM build directory: $BUILD"
else
  echo "Creating LLVM build directory: $BUILD"
fi

read -r -a EXTRA_CMAKE <<< "${LLVM_CMAKE_ARGS:-}"

PROJECTS='clang;lld;openmp'
RUNTIMES=compiler-rt
ZLIB_SUPPORT=OFF
if (( LLVM_MAJOR >= 22 )); then
  PROJECTS='clang;lld'
  RUNTIMES='compiler-rt;openmp'
fi

if (( LLVM_MAJOR >= 22 )) || [[ "${LLVM_OPENMP_OFFLOAD:-0}" == 1 ]]; then
  ZLIB_SUPPORT=FORCE_ON
  for required in include/zlib.h lib/libz.so; do
    [[ -f "$CONDA_PREFIX/$required" ]] || {
      echo "Missing Conda zlib development file: $CONDA_PREFIX/$required" >&2
      exit 2
    }
  done
fi

# The LLVM build does not include libc++,
# libc++abi, libunwind, clang-tools-extra, or libomptarget/offload runtimes.
CMAKE_CMD=(
  cmake
  -S "$SOURCE/llvm"
  -B "$BUILD"
  -G Ninja
  "-DCMAKE_BUILD_TYPE=$BUILD_TYPE"
  "-DCMAKE_INSTALL_PREFIX=$PREFIX"
  "-DCMAKE_C_COMPILER=$CC_BIN"
  "-DCMAKE_CXX_COMPILER=$CXX_BIN"
  "-DCMAKE_SYSROOT=$("$CXX_BIN" -print-sysroot)"
  "-DLLVM_ENABLE_PROJECTS=$PROJECTS"
  "-DLLVM_ENABLE_RUNTIMES=$RUNTIMES"
  -DOPENMP_ENABLE_LIBOMPTARGET=OFF
  -DLLVM_ENABLE_ASSERTIONS=OFF
  -DLLVM_ENABLE_DUMP=OFF
  "-DLLVM_TARGETS_TO_BUILD=$LLVM_TARGETS_CMAKE"
  -DLLVM_INCLUDE_BENCHMARKS=OFF
  -DLLVM_INCLUDE_EXAMPLES=OFF
  -DLLVM_INCLUDE_TESTS=OFF
  -DLLVM_ENABLE_OCAMLDOC=OFF
  -DLLVM_ENABLE_BINDINGS=OFF
  -DLLVM_TEMPORARILY_ALLOW_OLD_TOOLCHAIN=OFF
  -DLLVM_BUILD_LLVM_DYLIB=ON
  -DLLVM_ENABLE_LIBEDIT=OFF
  -DLLVM_ENABLE_LIBXML2=OFF
  -DCLANG_ENABLE_LIBXML2=OFF
  -DCLANG_INCLUDE_TESTS=OFF
  -DCLANG_TOOL_C_INDEX_TEST_BUILD=OFF
  -DCMAKE_DISABLE_FIND_PACKAGE_LibXml2=ON
  -DLLVM_ENABLE_ZSTD=OFF
  "-DLLVM_ENABLE_ZLIB=$ZLIB_SUPPORT"
  -DLLVM_ENABLE_LIBPFM=OFF
  "-DCMAKE_PREFIX_PATH=$CONDA_PREFIX"
  "-DCMAKE_BUILD_RPATH=$CONDA_PREFIX/lib"
  "-DCMAKE_INSTALL_RPATH=$PREFIX/lib;$CONDA_PREFIX/lib"
  -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON
  "-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,$CONDA_PREFIX/lib"
  "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-rpath-link,$CONDA_PREFIX/lib"
)

if [[ -n "${LLVM_LINK_JOBS:-}" ]]; then
  [[ "$LLVM_LINK_JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "LLVM_LINK_JOBS must be a positive integer" >&2; exit 2; }
  CMAKE_CMD+=("-DLLVM_PARALLEL_LINK_JOBS=$LLVM_LINK_JOBS")
fi

CMAKE_CMD+=("${EXTRA_CMAKE[@]}")

if [[ "$ZLIB_SUPPORT" == FORCE_ON ]]; then
  CMAKE_CMD+=(
    "-DZLIB_ROOT=$CONDA_PREFIX"
    "-DZLIB_INCLUDE_DIR:PATH=$CONDA_PREFIX/include"
    "-DZLIB_LIBRARY_RELEASE:FILEPATH=$CONDA_PREFIX/lib/libz.so"
    "-DZLIB_LIBRARY_DEBUG:FILEPATH=$CONDA_PREFIX/lib/libz.so"
  )
fi

if (( LLVM_MAJOR >= 22 )) || [[ "${LLVM_OPENMP_OFFLOAD:-0}" == 1 ]]; then
  GCC_INSTALL_DIR="$(dirname "$("$CXX_BIN" -print-file-name=crtbegin.o)")"
  [[ -f "$GCC_INSTALL_DIR/crtbegin.o" ]] || {
    echo "Conda GCC runtime not found: $GCC_INSTALL_DIR" >&2
    exit 2
  }
  RUNTIME_FLAGS="--gcc-install-dir=$GCC_INSTALL_DIR -isystem $CONDA_PREFIX/include"
  RUNTIME_LINK_FLAGS="--gcc-install-dir=$GCC_INSTALL_DIR -fuse-ld=lld -L$CONDA_PREFIX/lib -Wl,-rpath-link,$CONDA_PREFIX/lib"
  RUNTIME_ARGS=(
    "-DCMAKE_C_FLAGS:STRING=$RUNTIME_FLAGS"
    "-DCMAKE_CXX_FLAGS:STRING=$RUNTIME_FLAGS"
    "-DCMAKE_ASM_FLAGS:STRING=--gcc-install-dir=$GCC_INSTALL_DIR"
    "-DCMAKE_EXE_LINKER_FLAGS:STRING=$RUNTIME_LINK_FLAGS"
    "-DCMAKE_SHARED_LINKER_FLAGS:STRING=$RUNTIME_LINK_FLAGS"
    "-DCMAKE_MODULE_LINKER_FLAGS:STRING=$RUNTIME_LINK_FLAGS"
    "-DCMAKE_BUILD_RPATH:STRING=$CONDA_PREFIX/lib"
    "-DCMAKE_INSTALL_RPATH:STRING=$CONDA_PREFIX/lib"
  )
  RUNTIME_CMAKE_ARGS="$(IFS=';'; printf '%s' "${RUNTIME_ARGS[*]}")"
  CMAKE_CMD+=(
    "-DRUNTIMES_CMAKE_ARGS:STRING=$RUNTIME_CMAKE_ARGS"
    "-DBUILTINS_CMAKE_ARGS:STRING=$RUNTIME_CMAKE_ARGS"
  )
fi

printf 'Configuring LLVM:'
printf ' %q' "${CMAKE_CMD[@]}"
printf '\n'
"${CMAKE_CMD[@]}"

for option in LLVM_ENABLE_LIBEDIT LLVM_ENABLE_LIBXML2 LLVM_ENABLE_ZSTD LLVM_ENABLE_LIBPFM \
              CLANG_ENABLE_LIBXML2 CLANG_INCLUDE_TESTS CLANG_TOOL_C_INDEX_TEST_BUILD; do
  if ! grep -Eq "^${option}:[^=]+=OFF$" "$BUILD/CMakeCache.txt"; then
    echo "$option must be OFF for the standalone LLVM build." >&2
    exit 2
  fi
done
if ! grep -Eq "^LLVM_ENABLE_ZLIB:[^=]+=$ZLIB_SUPPORT$" "$BUILD/CMakeCache.txt"; then
  echo "LLVM_ENABLE_ZLIB must be $ZLIB_SUPPORT." >&2
  exit 2
fi
if ! grep -Eq '^CMAKE_DISABLE_FIND_PACKAGE_LibXml2:[^=]+=ON$' "$BUILD/CMakeCache.txt"; then
  echo "CMake must not discover LibXml2 for the standalone LLVM build." >&2
  exit 2
fi

if grep -Eq '(^|[[:space:]])(-lxml2|[^[:space:]]*/libxml2\.so([.0-9]*))([[:space:]]|$)|^build bin/c-index-test:' "$BUILD/build.ninja"; then
  echo "Unexpected libxml2 link or c-index-test target in the LLVM build graph." >&2
  exit 2
fi

if (( LLVM_MAJOR >= 22 )) || [[ "${LLVM_OPENMP_OFFLOAD:-0}" == 1 ]]; then
  cmake --build "$BUILD" --target clang lld --parallel "$JOBS"
  printf '#include <pthread.h>\nvoid *worker(void *p) { return p; }\nint main() { pthread_t t; return pthread_create(&t, 0, worker, 0) || pthread_join(t, 0); }\n' | \
    "$BUILD/bin/clang++" "--sysroot=$("$CXX_BIN" -print-sysroot)" \
    "--gcc-install-dir=$GCC_INSTALL_DIR" -fuse-ld=lld \
    -isystem "$CONDA_PREFIX/include" -L"$CONDA_PREFIX/lib" \
    -Wl,-rpath,"$CONDA_PREFIX/lib" -Wl,-rpath-link,"$CONDA_PREFIX/lib" \
    -pthread -x c++ - -o "$BUILD/quantom-pthread-check"
  "$BUILD/quantom-pthread-check"
  rm -f "$BUILD/quantom-pthread-check"

  RUNTIME_PROFILE="$BUILD/runtimes/quantom-runtime-args.txt"
  if [[ ! -f "$RUNTIME_PROFILE" ]] || ! grep -Fxq -- "$RUNTIME_CMAKE_ARGS" "$RUNTIME_PROFILE"; then
    clear_targets=()
    for stage in builtins runtimes; do
      if [[ -f "$BUILD/runtimes/$stage-bins/CMakeCache.txt" ]]; then
        clear_targets+=("$stage-clear")
      fi
    done
    if (( ${#clear_targets[@]} )); then
      cmake --build "$BUILD" --target "${clear_targets[@]}" --parallel "$JOBS"
      "${CMAKE_CMD[@]}"
    fi
    mkdir -p "$BUILD/runtimes"
    printf '%s\n' "$RUNTIME_CMAKE_ARGS" > "$RUNTIME_PROFILE"
  fi
fi

cmake --build "$BUILD" --target install --parallel "$JOBS"

for required in \
  "$PREFIX/bin/clang" \
  "$PREFIX/bin/clang++" \
  "$PREFIX/bin/llvm-config" \
  "$PREFIX/bin/ld.lld" \
  "$PREFIX/lib/cmake/llvm/LLVMConfig.cmake" \
  "$PREFIX/lib/cmake/clang/ClangConfig.cmake"; do
  [[ -e "$required" ]] || { echo "LLVM install missing required file: $required" >&2; exit 1; }
done

if ! compgen -G "$PREFIX/lib/libLLVM.so*" >/dev/null; then
  echo "LLVM install missing shared libLLVM under $PREFIX/lib" >&2
  exit 1
fi

for artifact in "$PREFIX/lib/libLLVM.so" "$PREFIX/bin/clang" "$PREFIX/lib/libclang.so"; do
  [[ -e "$artifact" ]] || continue
  dependencies="$(ldd "$artifact")"
  forbidden='not found|lib(edit|xml2|zstd)\.so'
  if [[ "$ZLIB_SUPPORT" == OFF ]]; then forbidden+='|libz\.so'; fi
  if grep -Eq "$forbidden" <<< "$dependencies"; then
    echo "Unexpected standalone LLVM dependencies in $artifact:" >&2
    echo "$dependencies" >&2
    exit 2
  fi
  if [[ "$ZLIB_SUPPORT" == FORCE_ON ]]; then
    zlib_path="$(awk '$1 ~ /^libz[.]so/ && $2 == "=>" { print $3; exit }' <<< "$dependencies")"
    if [[ -n "$zlib_path" && ! "$zlib_path" -ef "$CONDA_PREFIX/lib/libz.so" ]]; then
      echo "LLVM is linked against non-Conda zlib: $zlib_path" >&2
      exit 2
    fi
  fi
done

"$PREFIX/bin/llvm-config" --version
"$PREFIX/bin/clang++" --version
"$PREFIX/bin/ld.lld" --version

cat > "$PREFIX/quantom-llvm-info.txt" <<INFO
build_profile=conda-minimal-v2
zlib=$ZLIB_SUPPORT
version=$VERSION
ref=$REF
commit=$COMMIT
requested_targets=$TARGET_SPEC
llvm_targets=$LLVM_TARGETS_CMAKE
host_cc=$CC_BIN
host_cxx=$CXX_BIN
host_glibc=$(getconf GNU_LIBC_VERSION)
gcc_sysroot=$("$CXX_BIN" -print-sysroot)
INFO

echo
echo "LLVM installed successfully"
echo "  prefix:  $PREFIX"
echo "  clang:   $PREFIX/bin/clang"
echo "  targets: $LLVM_TARGETS_CMAKE"
echo
echo "Use this LLVM to build AdaptiveCpp with:"
echo "  make install-acpp ACPP_PREFIX=/path/to/adaptivecpp LLVM_PREFIX='$PREFIX'"
