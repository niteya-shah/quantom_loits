openmp_cuda_single_device() {
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
}

openmp_cuda_environment() {
    local root
    root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    unset LLVM_PREFIX ACPP_PREFIX DPCPP_PREFIX
    source "$root/sycl/cuda-includes.sh"
    cuda_isolate_environment
}

openmp_cuda_runtime() {
    local prefix="$1"
    OPENMP_LIBOMP="$(find -L "$prefix/lib" -name libomp.so -print -quit)"
    OPENMP_LIBOMPTARGET="$(find -L "$prefix/lib" -name libomptarget.so -print -quit)"
    if [[ ! -f "$OPENMP_LIBOMP" || ! -f "$OPENMP_LIBOMPTARGET" ]]; then
        echo "Missing OpenMP host or target runtime under $prefix/lib" >&2
        return 2
    fi
    OPENMP_OMP_DIR="$(dirname "$OPENMP_LIBOMP")"
    OPENMP_TARGET_DIR="$(dirname "$OPENMP_LIBOMPTARGET")"
    export LD_LIBRARY_PATH="$OPENMP_OMP_DIR:$OPENMP_TARGET_DIR:$prefix/lib:$prefix/lib64:$LD_LIBRARY_PATH"
}

openmp_cuda_verify_runtime() {
    local dependencies libomp libomptarget
    dependencies="$(ldd "$1")" || return 2
    printf '%s\n' "$dependencies"
    libomp="$(awk '$1 ~ /^libomp[.]so([.]|$)/ && $2 == "=>" { print $3; exit }' <<< "$dependencies")"
    libomptarget="$(awk '$1 ~ /^libomptarget[.]so([.]|$)/ && $2 == "=>" { print $3; exit }' <<< "$dependencies")"
    if grep -q 'not found' <<< "$dependencies" ||
       [[ ! "$libomp" -ef "$OPENMP_LIBOMP" || ! "$libomptarget" -ef "$OPENMP_LIBOMPTARGET" ]]; then
        echo "OpenMP library resolution does not match the offload LLVM installation" >&2
        return 2
    fi
}

openmp_offload_environment() {
    local site="$1" root build prefix
    case "$site" in
        mercury|phoenix)
            root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
            build="$root/build/offload-$site"
            if [[ ! -s "$build/llvm-prefix.txt" ]]; then
                echo "Run SITE=$site bash openmp/build-offload.sh first" >&2
                return 2
            fi
            prefix="$(cat "$build/llvm-prefix.txt")"
            openmp_cuda_environment || return
            openmp_cuda_single_device
            openmp_cuda_runtime "$prefix" || return
            ;;
        aurora)
            export ZE_FLAT_DEVICE_HIERARCHY=FLAT
            export ZE_AFFINITY_MASK="${ZE_AFFINITY_MASK:-0}"
            export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
            export LIBOMPTARGET_PLUGIN=LEVEL_ZERO
            export LIBOMPTARGET_DEVICETYPE=GPU
            ;;
    esac
    export OMP_TARGET_OFFLOAD=MANDATORY
}
