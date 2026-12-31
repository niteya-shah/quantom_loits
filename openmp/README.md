# OpenMP LOITS backend

The OpenMP backend mirrors the C++ backend API while parallelizing the native
forward and reverse-mode VJP kernels with OpenMP. The computational core uses
raw contiguous pointers and has no Torch dependency; Torch is confined to the
binding and autograd integration layer.

Build from the repository root:

    make build-openmp

Run correctness tests:

    make test-openmp

Run the training benchmark:

    OMP_NUM_THREADS=32 python benchmark_training.py --backend openmp --device cpu --site instinct --events 100000

Run the deep profiler:

    OMP_NUM_THREADS=32 python benchmark_training.py --backend openmp --device cpu --site instinct --events 100000 --regions --trace

## GPU target offload (H200 / MI300A / PVC)

The CPU kernels and build are unchanged. GPU kernels use the same source with
`QUANTOM_OPENMP_OFFLOAD`, device pointers from PyTorch, and synchronous target
regions. Only the cell-allocation and compaction scalar results return to the
host. GPU execution granularity remains one iteration per existing outer loop;
no GPU-specific algorithm tuning has been done.

In the site Torch environment, select an offload-enabled Clang:

    SITE=mercury OMP_OFFLOAD_CXX=/path/to/clang++ bash openmp/build-offload.sh

On MI300A, use the ROCm OpenMP compiler (load the appropriate ROCm module first):

    SITE=odyssey OMP_OFFLOAD_CXX=amdclang++ bash openmp/build-offload.sh

If an offload-enabled Clang is not installed, build the pinned LLVM source
using a separate build directory and installation prefix:

    SITE=mercury bash openmp/install-llvm-offload.sh

Use the printed compiler path with `OMP_OFFLOAD_CXX`. Additional compiler
options can be passed via `OMP_OFFLOAD_FLAGS`. The existing LLVM/SYCL
installation is not modified.

The offload build checks that an actual target device can read and write
Torch-allocated GPU memory. Then validate events and gradients before timing:

    (
        source openmp/offload-env.sh
        openmp_offload_environment mercury &&
        SITE=mercury python compare_backend_torch.py --backend openmp --device cuda --events 100000 --grid 100
    )
    SITE=mercury BACKENDS=openmp OUTPUT_ROOT=results/openmp_offload bash run_gpu_experiments.sh

Replace `mercury` with `odyssey` on MI300A or `phoenix` on H200.
On Aurora, use the site frameworks environment and oneAPI compiler:

    SITE=aurora bash openmp/build-offload.sh

    (
        source openmp/offload-env.sh
        openmp_offload_environment aurora &&
        SITE=aurora python compare_backend_torch.py --backend openmp --device xpu --events 100000 --grid 100
    )

    SITE=aurora BACKENDS=openmp OUTPUT_ROOT=results/openmp_offload bash run_gpu_experiments.sh
