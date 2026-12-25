import csv
import hashlib
import importlib.metadata
import json
import math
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


def read_json(path):
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def package_versions():
    versions = {}
    for package in ("torch", "triton", "pytorch-triton", "pytorch-triton-rocm",
                    "pytorch-triton-xpu", "jax", "jaxlib"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def compatible(details, backend, device):
    if not details:
        return False
    expected = package_versions()
    packages = details.get("packages", {})
    names = ("jax", "jaxlib") if backend == "jax" else (
        "torch", "triton", "pytorch-triton", "pytorch-triton-rocm", "pytorch-triton-xpu")
    if any(packages.get(name) != expected.get(name) for name in names):
        return False
    keys = []
    if device != "cpu" and backend == "jax":
        keys += ["XLA_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_ALLOCATOR"]
    if device == "xpu":
        keys += ["ZE_FLAT_DEVICE_HIERARCHY", "ZE_AFFINITY_MASK"]
        if details.get("modules", "") != os.environ.get("LOADEDMODULES", ""):
            return False
    if backend == "sycl":
        keys += ["ONEAPI_DEVICE_SELECTOR", "ACPP_VISIBILITY_MASK"]
        variant = os.environ.get("QUANTOM_SYCL_VARIANT", "")
        try:
            import ast
            metadata = ast.literal_eval((Path(__file__).parent / "sycl/build" / variant / "variant.py")
                                        .read_text().split("=", 1)[1].strip())
        except (OSError, ValueError, SyntaxError, IndexError):
            return False
        if details.get("sycl") != metadata:
            return False
    env = details.get("runtime_env", {})
    return all(env.get(key, "") == os.environ.get(key, "") for key in keys)


def matches(row, metadata):
    return all(str(row.get(key)) == str(value) for key, value in metadata.items())


def complete_csv(path, metadata, iterations, occurrence, metric, region=None):
    try:
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows or not all(matches(row, metadata) for row in rows):
            return False
        if region is not None:
            rows = [row for row in rows if row.get("region") == region]
        return (len(rows) == iterations
                and sorted(int(row[occurrence]) for row in rows) == list(range(iterations))
                and all(math.isfinite(float(row[metric])) and float(row[metric]) >= 0 for row in rows))
    except (OSError, ValueError, TypeError, KeyError, csv.Error):
        return False


def status(site, implementation, events, kind, state):
    print(f"{site} {implementation} e{events} {kind}: {state}", flush=True)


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
    packages = package_versions()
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
    argv = [arg for arg in sys.argv if arg not in ("--diagnostics", "--regions", "--trace", "--resume", "--status-only", "--retry-oom", "--inductor-inspection")]
    with path.open("w") as log:
        return subprocess.run([sys.executable, *argv, "--diagnostic-only"], env=env,
                              stdout=log, stderr=subprocess.STDOUT).returncode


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
