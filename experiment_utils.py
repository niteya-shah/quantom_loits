import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path


JAX_REGIONS = {"allocation", "dense_events", "theory", "discriminator_loss", "generator_term", "adam_step"}


def command(*args):
    try:
        return subprocess.check_output(args, stderr=subprocess.STDOUT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def provenance(device, framework):
    root = Path(__file__).resolve().parent
    revision = command("git", "-C", str(root), "rev-parse", "HEAD")
    digest = hashlib.sha256()
    sources = command("git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard")
    for name in sorted(set(sources.splitlines())):
        path = root / name
        if path.is_file() and path.suffix in {".py", ".cpp", ".hpp", ".sh", ".toml"} and not name.startswith("results/"):
            digest.update(name.encode() + b"\0" + path.read_bytes())
    affinity = sorted(os.sched_getaffinity(0))
    packages = {}
    for package in ("torch", "triton", "pytorch-triton", "pytorch-triton-rocm", "pytorch-triton-xpu", "jax", "jaxlib"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    details = dict(
        git_commit=revision, source_sha256=digest.hexdigest(),
        hostname=platform.node(), platform=platform.platform(), python=sys.version,
        affinity=affinity, device=str(device), packages=packages,
        compiler=command(os.environ.get("CXX", "g++"), "--version"),
        modules=os.environ.get("LOADEDMODULES", ""),
        runtime_env={key: value for key, value in os.environ.items()
                     if key.startswith(("OMP_", "MKL_", "ZE_", "SYCL_", "ACPP_", "ONEAPI_", "CUDA_", "ROCR_", "HIP_", "QUANTOM_", "XLA_", "JAX_", "TRITON_"))},
    )
    triton_commit = Path(sys.prefix) / "triton-cpu-commit.txt"
    if triton_commit.exists():
        details["triton_cpu_commit"] = triton_commit.read_text().strip()
    if framework == "torch":
        import torch
        details.update(torch_version=torch.__version__, cuda_version=torch.version.cuda,
                       hip_version=torch.version.hip)
        if str(device).startswith("cuda"):
            details["device_name"] = torch.cuda.get_device_name(device)
        elif str(device).startswith("xpu"):
            details["device_name"] = torch.xpu.get_device_name(device)
        else:
            details["device_name"] = command("lscpu")
        if os.environ.get("QUANTOM_SYCL_VARIANT"):
            from sycl.backend import _read_metadata
            details["sycl"] = _read_metadata()
    else:
        details.update(device_name=device.device_kind, jax_platform=device.platform)
    return details


def write_provenance(path, device, framework):
    path.write_text(json.dumps(provenance(device, framework), indent=2) + "\n")


def phase(name):
    print(f"QUANTOM_PHASE {name}", file=sys.stderr, flush=True)


def diagnostic_run(path, framework):
    env = os.environ.copy()
    if framework == "torch":
        env.pop("TORCHINDUCTOR_CACHE_DIR", None)
        env["TORCH_LOGS"] = "recompiles,graph_breaks"
    else:
        env["JAX_LOG_COMPILES"] = "1"
        env["JAX_ENABLE_COMPILATION_CACHE"] = "false"
    argv = [arg for arg in sys.argv if arg not in ("--diagnostics", "--regions", "--trace")]
    with path.open("w") as log:
        subprocess.run([sys.executable, *argv, "--diagnostic-only"], env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def compilation_counts(path, framework):
    if not path.exists():
        return {}
    lines = path.read_text().splitlines()
    if "QUANTOM_PHASE complete" not in lines:
        return {}
    seen = Counter()
    current = "initialization"
    counts = Counter()
    for line in lines:
        if line.startswith("QUANTOM_PHASE "):
            current = line.split()[-1]
            continue
        if framework == "torch":
            if "Recompiling function " in line:
                counts[f"{current}_recompile_events"] += 1
            if "hit config.recompile_limit" in line or "hit config.cache_size_limit" in line:
                counts[f"{current}_recompile_limit_events"] += 1
            if "Graph break in" in line:
                counts[f"{current}_graph_break_events"] += 1
        else:
            match = re.search(r"\bCompiling (?:jit\(([^)]+)\)|([^ ]+))", line)
            if match:
                name = match.group(1) or match.group(2)
                counts[f"{current}_compile_events"] += 1
                if name in JAX_REGIONS:
                    counts[f"{current}_region_compile_events"] += 1
                    if seen[name]:
                        counts[f"{current}_repeat_region_compile_events"] += 1
                    seen[name] += 1
    if framework == "torch":
        keys = ("recompile_events", "graph_break_events", "recompile_limit_events")
    else:
        keys = ("compile_events", "region_compile_events", "repeat_region_compile_events")
    return {f"{stage}_{key}": counts[f"{stage}_{key}"]
            for stage in ("initialization", "warmup", "measurement") for key in keys}
