cuda_isolate_environment() {
    [[ -n "${CONDA_PREFIX:-}" && -d "$CONDA_PREFIX" ]] || {
        echo "Activate the CUDA Conda environment." >&2
        return 2
    }
    unset CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH OBJC_INCLUDE_PATH LIBRARY_PATH
    unset CUDA_INC_PATH CUDA_INCLUDE_DIRS ACPP_CUDA_PATH ACPP_CUDA_CXX_FLAGS ACPP_CUDA_LINK_LINE
    unset ACPP_CONFIG_FILE_DIR CUDACXX CUDAHOSTCXX CUDAFLAGS NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS
    unset SYCL_EXTRA_FLAGS
    export CUDA_PATH="$CONDA_PREFIX" CUDA_HOME="$CONDA_PREFIX" CUDAToolkit_ROOT="$CONDA_PREFIX"
    export PATH="$CONDA_PREFIX/bin:$PATH"
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/targets/x86_64-linux/lib${LLVM_PREFIX:+:$LLVM_PREFIX/lib}${ACPP_PREFIX:+:$ACPP_PREFIX/lib}${DPCPP_PREFIX:+:$DPCPP_PREFIX/lib}"
}

cuda_include_flags() {
    local root dir header resolved found
    root="$(realpath -e "$1")" || return 2
    [[ -n "${CONDA_PREFIX:-}" && "$root" -ef "$CONDA_PREFIX" ]] || {
        echo "CUDA toolkit must be in the active Conda environment." >&2
        return 2
    }
    local dirs=("$root/targets/x86_64-linux/include" "$root/include"
                "$root/targets/x86_64-linux/include/cccl" "$root/include/cccl")
    CUDA_INCLUDE_FLAGS=()
    for dir in "${dirs[@]}"; do
        [[ -d "$dir" ]] || continue
        resolved="$(realpath -e "$dir")" || return 2
        if [[ "$resolved" != "$root/"* ]]; then
            echo "External CUDA include directory: $dir -> $resolved" >&2
            return 2
        fi
        CUDA_INCLUDE_FLAGS+=("-I$dir")
    done
    for header in cuda.h cuda_runtime.h crt/math_functions.hpp crt/host_runtime.h \
                  texture_fetch_functions.h texture_indirect_functions.h curand_mtgp32_kernel.h nv/target; do
        found=
        for dir in "${dirs[@]}"; do
            if [[ -f "$dir/$header" ]]; then
                found="$(realpath -e "$dir/$header")" || return 2
                [[ "$found" == "$root/"* ]] || {
                    echo "External CUDA header: $dir/$header -> $found" >&2
                    return 2
                }
                if [[ "$header" == cuda.h ]]; then
                    CUDA_HEADER_DIR="$dir"
                    grep -Eq '^[[:space:]]*#[[:space:]]*define[[:space:]]+CUDA_VERSION[[:space:]]+12090([[:space:]]|$)' "$found" || {
                        echo "Expected CUDA 12.9 headers: $found" >&2
                        return 2
                    }
                fi
                break
            fi
        done
        if [[ -z "$found" ]]; then
            echo "Missing CUDA development header: $header under $root" >&2
            return 2
        fi
    done
    CUDA_LIBRARY_DIR=
    for dir in "$root/targets/x86_64-linux/lib" "$root/lib" "$root/lib64"; do
        [[ -f "$dir/libcudart.so" ]] || continue
        resolved="$(realpath -e "$dir/libcudart.so")" || return 2
        [[ "$resolved" == "$root/"* ]] || {
            echo "External CUDA runtime: $resolved" >&2
            return 2
        }
        CUDA_LIBRARY_DIR="$dir"
        break
    done
    [[ -n "$CUDA_LIBRARY_DIR" && -x "$root/bin/nvcc" ]] || {
        echo "Incomplete CUDA toolkit under $root." >&2
        return 2
    }
}
