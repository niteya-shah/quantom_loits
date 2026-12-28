import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import counters


def execute(command, directory, env, name, stdout=None, cwd=None):
    print("+", " ".join(map(str, command)), flush=True)
    with (directory / (name + ".command.json")).open("w") as f:
        json.dump(list(map(str, command)), f, indent=2)
    with (directory / (name + ".log")).open("w") as log:
        if stdout is None:
            subprocess.run(command, env=env, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, check=True)
        else:
            with Path(stdout).open("w") as out:
                subprocess.run(command, env=env, cwd=cwd, stdout=out, stderr=log, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--platform", choices=["cpu","nvidia","amd","intel"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--advisor-root", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("workload", nargs=argparse.REMAINDER)
    a = p.parse_args()
    work = a.workload[1:] if a.workload[:1] == ["--"] else a.workload
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=a.resume)
    env = dict(os.environ, LC_ALL="C")
    platform = a.platform
    intel_lowlevel = platform == "intel" and a.advisor_root is None
    if intel_lowlevel:
        for key in ("ZET_ENABLE_PROGRAM_INSTRUMENTATION", "ZET_ENABLE_METRICS", "PTI_ENABLE_COLLECTION"):
            env.pop(key, None)
    tool = {"cpu":"perf", "nvidia":"ncu", "amd":env.get("LOITS_ROCPROFV3", "rocprofv3"),
            "intel":"unitrace" if intel_lowlevel else "advisor"}[platform]
    if not shutil.which(tool):
        p.error(f"{tool} is not on PATH")
    if platform == "intel" and not intel_lowlevel:
        try:
            import ittapi.compat
        except ImportError:
            p.error("install ittapi: python -m pip install --only-binary=:all: ittapi==1.2.1")
    device = {"cpu":"cpu", "nvidia":"cuda", "amd":"cuda", "intel":"xpu"}[platform]
    cmd = [sys.executable, "-m", "empirical_roofline.workload", "--device", device, *work]

    def target(mode, meta):
        return [*cmd, "--platform", mode, "--output", str(meta)]

    timed = out/"timing.json"
    measured = out/"profile.json"
    reuse_timing = a.resume and timed.is_file()
    if a.resume and (out/"point.csv").exists():
        p.error("completed point already exists; use a fresh --out")
    if reuse_timing:
        previous = json.loads((out/"timing.command.json").read_text())
        if previous != list(map(str, target("timing", timed))):
            p.error("existing timing command differs; use a fresh --out")
        archive = out/f"failed-{time.time_ns()}"
        archive.mkdir()
        for path in list(out.iterdir()):
            if not path.name.startswith(("timing.", "failed-")):
                shutil.move(str(path), archive/path.name)
        print(f"Reusing timing: {timed}", flush=True)

    provenance = {"platform": platform, "argv": sys.argv, "python": sys.version,
                  "affinity": sorted(os.sched_getaffinity(0)), "hostname": os.uname().nodename,
                  "env": {k:v for k,v in env.items() if k.startswith(
                      ("OMP_", "MKL_", "QUANTOM_", "ACPP_", "SYCL_", "ZE_", "ONEAPI_",
                       "CUDA_", "HIP_", "ROCR_", "XLA_", "JAX_", "TRITON_", "TORCHINDUCTOR_", "LOITS_",
                       "GTPIN_", "ZET_", "PTI_", "LOADEDMODULES"))}}
    for name, command in (("git",["git","rev-parse","HEAD"]), ("tool",[tool,"--version"]),
                          ("packages",[sys.executable,"-m","pip","freeze"])):
        result = subprocess.run(command, text=True, capture_output=True)
        provenance[name] = result.stdout + result.stderr
    info = {"cpu":["lscpu"], "nvidia":["nvidia-smi","-q"],
            "amd":["rocminfo"], "intel":["sycl-ls"]}[platform]
    if shutil.which(info[0]):
        result = subprocess.run(info, text=True, capture_output=True)
        (out/"device.txt").write_text(result.stdout + result.stderr)
    (out/"provenance.json").write_text(json.dumps(provenance, indent=2))
    if not reuse_timing:
        execute(target("timing", timed), out, env, "timing")
    timing = json.loads(timed.read_text())

    if platform == "cpu":
        ctl, ack = out/"control", out/"ack"
        os.mkfifo(ctl)
        os.mkfifo(ack)
        env.update(LOITS_PERF_CTL=str(ctl), LOITS_PERF_ACK=str(ack))
        events = ["fp_ret_sse_avx_ops.all",
                  *(f"amd_df/dram_channel_data_controller_{i}/" for i in (2,3,4,5))]
        raw = out/"perf.csv"
        try:
            execute(["perf","stat","-a","--per-socket","--no-big-num","-x",";",
                     "-e",",".join(events),"--delay=-1",f"--control=fifo:{ctl},{ack}",
                     "-o",str(raw),"--",*target("cpu",measured)], out, env, "perf")
        finally:
            ctl.unlink(missing_ok=True)
            ack.unlink(missing_ok=True)
        fp, data = counters.cpu(raw)
    elif platform == "nvidia":
        raw = out/"ncu.csv"
        execute(["ncu","--profile-from-start","off","--replay-mode","application",
                 "--cache-control","none","--clock-control","none","--csv","--page","details",
                 "--print-units","base","--metrics",",".join([*counters.NVIDIA_WEIGHT,*counters.NVIDIA_BYTES]),
                 "--log-file",str(raw),"--export",str(out/"ncu"),*target("nvidia",measured)],
                out, env, "ncu")
        fp, data = counters.nvidia(raw)
    elif platform == "amd":
        # One metric per pass avoids architecture-specific PMC scheduling conflicts.
        jobs = out/"pmc.txt"
        jobs.write_text("".join(f"pmc: {metric}\n" for metric in [*counters.AMD_WEIGHT,*counters.AMD_MEMORY]))
        raw = out/"rocprof"
        execute([tool,"-i",str(jobs),"--marker-trace","--output-format","csv",
                 "--output-directory",str(raw),"--",*target("amd",measured)], out, env, "rocprof")
        fp, data = counters.amd(raw, 3*timing["iterations"])
    elif intel_lowlevel:
        from .intel import profile
        fp, data = profile(out, env, target, execute)
    else:
        root = a.advisor_root or Path(shutil.which("advisor")).resolve().parent.parent
        root = root.resolve()
        examples = root/"pythonapi"/"examples"
        if not all((examples/name).exists() for name in ("survey_gpu.py", "gpu_roofs.py")):
            p.error("specify --advisor-root containing pythonapi/examples/")
        excluded = env.get("LOITS_ADVISOR_EXCLUDE", "libtorch_cpu.so,libtorch_python.so,libmkl_core.so")
        scope = ["--module-filter-mode=exclude", f"--module-filter={excluded}"] if excluded else []
        project = out/"advisor"
        for phase, options in [("survey", ["--interval=1"]),("tripcounts", ["--flop", "--no-trip-counts"])]:
            execute([
                "advisor", f"--collect={phase}", "--profile-gpu", "--start-paused",
                "--profile-python=off", *scope,
                f"--executable-of-interest={Path(sys.executable).resolve()}",
                f"--project-dir={project}", *options,
                "--", "/bin/bash", "-c", '"$@"; exit $?', "loits",
                *target("intel", measured)
            ], out, env, phase)
        raw = out/"advisor_gpu.txt"
        execute(["advisor-python",str(examples/"survey_gpu.py"),str(project)],
                out, env, "advisor_export", stdout=raw)
        execute(["advisor-python",str(examples/"gpu_roofs.py"),str(project)],
                out, env, "advisor_roofs", stdout=out/"advisor_roofs.txt")
        if "gpu_compute_performance_gflop" not in raw.read_text():
            exports = [f for f in project.rglob("*.txt")
                       if "gpu_compute_performance_gflop" in f.read_text(errors="replace")]
            if len(exports) != 1:
                raise RuntimeError("Advisor export schema unavailable; inspect collected project")
            shutil.copyfile(exports[0],raw)
        fp, data = counters.intel(raw)

    expected = 3 * timing["iterations"]
    profiles = list(out.glob("profile.*.json"))
    if not profiles or len(timing["regions_ns"]) != expected:
        raise RuntimeError("incomplete LOITS regions")
    for path in profiles:
        profile = json.loads(path.read_text())
        for key in ("backend","device","implementation","events","grid","params","threads",
                    "seed","warmup","iterations","eager","counts"):
            if profile[key] != timing[key]:
                raise RuntimeError(f"{path}: profiling and timing disagree on {key}")
        if len(profile["regions_ns"]) != expected:
            raise RuntimeError(f"{path}: incomplete LOITS regions")
    elapsed = sum(ns for _,ns in timing["regions_ns"]) / 1e9
    if not (fp > 0 and data > 0 and elapsed > 0):
        raise RuntimeError("invalid counters or timing")
    result = {k:timing[k] for k in ("backend","device","implementation","events","grid","threads","iterations")}
    result.update(platform=platform, flops=fp, bytes=data, seconds=elapsed,
                  flop_per_byte=fp/data, gflops=fp/elapsed/1e9, gb_s=data/elapsed/1e9)
    with (out/"point.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=result)
        writer.writeheader()
        writer.writerow(result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
