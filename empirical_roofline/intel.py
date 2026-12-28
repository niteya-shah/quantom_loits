import csv
import re
import shutil
import sys
from pathlib import Path


def hbm(path):
    files = sorted(Path(path).glob("ComputeBasic.metrics.*.csv"))
    if len(files) != 1:
        raise ValueError(f"expected one ComputeBasic metric file, found {files}")
    total = 0
    kernels = 0
    header = None
    required = ("GPU_MEMORY_BYTE_READ[bytes]", "GPU_MEMORY_BYTE_WRITE[bytes]")
    bad_flags = ("OverrunOccured", "ReportError", "ReportLost",
                 "ReportInconsistent", "ReportCtxSwitchLost",
                 "ReportWithoutWorkload", "ReportContextMismatch")
    with files[0].open() as f:
        for row in csv.reader(f):
            if not row:
                continue
            if row[0] == "Kernel":
                header = row
                if any(key not in header for key in required):
                    raise ValueError("missing HBM metrics")
            elif header and len(row) == len(header):
                values = dict(zip(header, row))
                if any(int(values.get(key, "0")) != 0 for key in bad_flags):
                    raise ValueError(f"invalid Level Zero metric report: {values}")
                total += sum(int(values[key]) for key in required)
                kernels += 1
    if kernels == 0 or total <= 0:
        raise ValueError("no HBM traffic recorded")
    return total


def flops(path):
    files = list(Path(path).rglob("simdprof.txt"))
    if len(files) != 1:
        raise ValueError(f"expected one GTPin report, found {files}")
    report = files[0].read_text()
    if re.findall(r"^LOITS_GTPIN_ERRORS: (\d+)\s*$", report, re.M) != ["0"]:
        raise ValueError(f"GTPin reported incomplete instrumentation: {files[0]}")
    values = []
    for bits in (32, 64):
        matches = re.findall(rf"^LOITS_FP{bits}_FLOPS: (\d+)\s*$", report, re.M)
        if len(matches) != 1:
            raise ValueError(f"missing FP{bits} count: {files[0]}")
        values.append(int(matches[0]))
    return tuple(values)


def profile(out, env, target, execute):
    root = Path(env.get("GTPIN_ROOT", str(Path.home() / "local/gtpin"))).resolve()
    kit = root / "Profilers" if (root / "Profilers").is_dir() else root
    lib = kit / "Lib/intel64/libgtpin.so"
    if not lib.is_file():
        raise FileNotFoundError(lib)

    repo = Path(__file__).resolve().parent.parent
    env = dict(env, PYTHONPATH=str(repo) + (
        ":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""))
    build = out / "gtpin-build"
    source = build / "source"
    shutil.copytree(kit / "Examples", source)
    execute(["patch", "--batch", "--ignore-whitespace", "-p1", "-i", str(Path(__file__).with_name("gtpin-flops.patch"))],
            out, env, "gtpin_patch", cwd=source)
    build_env = dict(env, GTPIN_KIT=str(kit))
    execute(["cmake", "-S", str(source), "-B", str(build / "build"),
             "-DCMAKE_BUILD_TYPE=Release", "-DARCH=intel64"],
            out, build_env, "gtpin_configure")
    execute(["cmake", "--build", str(build / "build"), "--target", "simdprof", "-j", "4"],
            out, build_env, "gtpin_build")
    tools = list((build / "build").rglob("simdprof.so"))
    if len(tools) != 1:
        raise RuntimeError(f"expected one built GTPin tool, found {tools}")

    arithmetic = out / "gtpin"
    arithmetic.mkdir()
    arithmetic_env = dict(env, LOITS_GTPIN_LIB=str(lib),
                          LOITS_GTPIN_TOOL=str(tools[0]),
                          ZET_ENABLE_PROGRAM_INSTRUMENTATION="1",
                          ZE_ENABLE_TRACING_LAYER="1",
                          LD_LIBRARY_PATH=str(lib.parent) + (
                              ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""))
    smoke = out / "gtpin-smoke"
    smoke.mkdir()
    execute([sys.executable, "-c", """
from empirical_roofline.workload import Region
region = Region("intel-flops")
import torch
x = torch.ones(10**6, device="xpu", dtype=torch.float64)
x.add_(1)
torch.xpu.synchronize()
region.switch(True)
x.add_(1)
torch.xpu.synchronize()
region.switch(False)
"""], out, arithmetic_env, "gtpin_smoke", cwd=smoke)
    fp32, fp64 = flops(smoke)
    print(f"GTPin smoke: FP32={fp32}, FP64={fp64}", flush=True)
    if fp64 != 10**6:
        raise RuntimeError("FP64 add validation failed; inspect gtpin-smoke report")

    memory = out / "unitrace"
    memory.mkdir()
    memory_env = dict(env, PTI_ENABLE_COLLECTION="0")
    execute(["unitrace", "--metric-query", "--group", "ComputeBasic",
             "--conditional-collection", "-o", "ComputeBasic.csv",
             *target("intel-memory", out / "profile.memory.json")],
            out, memory_env, "unitrace", cwd=memory)

    execute(target("intel-flops", out / "profile.flops.json"),
            out, arithmetic_env, "gtpin", cwd=arithmetic)

    fp32, fp64 = flops(arithmetic)
    data = hbm(memory)
    print(f"PVC: FP32={fp32}, FP64={fp64}, HBM bytes={data}", flush=True)
    return fp32 + fp64, data
