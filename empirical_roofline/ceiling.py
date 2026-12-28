import argparse
import csv
import os
import subprocess
import tempfile
import time
from pathlib import Path



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--platform", choices=["cpu","nvidia","amd","intel"], required=True)
    p.add_argument("--threads", type=int, default=len(os.sched_getaffinity(0)))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.platform == "cpu":
        with tempfile.TemporaryDirectory() as d:
            exe = str(Path(d)/"roof")
            subprocess.run(["gcc","-O3","-mavx2","-mfma","-fopenmp",
                            str(Path(__file__).with_name("ceiling_cpu.c")),"-o",exe],check=True)
            env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), OMP_PLACES="cores", OMP_PROC_BIND="spread")
            result = subprocess.check_output([exe],env=env,text=True)
            values = dict(line.split(",") for line in result.splitlines())
            bw, peak = float(values["bandwidth_gb_s"]), float(values["compute_gflops"])
    else:
        from .ceiling_gpu import gpu
        bw, peak = gpu("xpu" if a.platform=="intel" else "cuda")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["platform","bandwidth_gb_s","compute_gflops"])
        w.writerow([a.platform,bw,peak])
    print(a.out, bw, peak)


if __name__ == "__main__":
    main()
