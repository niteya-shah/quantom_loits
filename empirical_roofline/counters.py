import csv
import re
from collections import defaultdict
from pathlib import Path


NVIDIA_WEIGHT = {
    "smsp__sass_thread_inst_executed_op_dadd_pred_on.sum": 1,
    "smsp__sass_thread_inst_executed_op_dmul_pred_on.sum": 1,
    "smsp__sass_thread_inst_executed_op_dfma_pred_on.sum": 2,
    "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum": 1,
    "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum": 1,
    "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum": 2,
}
NVIDIA_BYTES = ["dram__bytes_read.sum", "dram__bytes_write.sum"]
AMD_WEIGHT = {f"SQ_INSTS_VALU_{op}_F{bits}": 64 * (2 if op == "FMA" else 1)
              for bits in (32, 64) for op in ("ADD", "MUL", "FMA", "TRANS")}
AMD_MEMORY = ["TCC_EA0_RDREQ", "TCC_EA0_RDREQ_32B", "TCC_BUBBLE",
              "TCC_EA0_WRREQ", "TCC_EA0_WRREQ_64B"]


def number(s):
    return float(s.replace(",", "").strip())


def require_metrics(values, metrics):
    missing = set(metrics) - set(values)
    if missing:
        raise ValueError(f"missing counters: {sorted(missing)}")


def cpu(path):
    events = defaultdict(float)
    with Path(path).open() as f:
        for row in csv.reader(f, delimiter=";"):
            # --per-socket: socket, number of CPUs, count, unit, event, runtime, running%.
            if not row or not re.fullmatch(r"S\d+", row[0]):
                continue
            event = row[4]
            if event == "fp_ret_sse_avx_ops.all" or event.startswith("amd_df/"):
                if len(row) < 7 or number(row[6]) < 99:
                    raise ValueError(f"counter multiplexed or unavailable: {row}")
                events[event] += number(row[2])
    require_metrics(events, ["fp_ret_sse_avx_ops.all",
        *(f"amd_df/dram_channel_data_controller_{i}/" for i in (2,3,4,5))])
    return events["fp_ret_sse_avx_ops.all"], 64 * sum(v for k,v in events.items() if k.startswith("amd_df/"))


def nvidia(path):
    values = defaultdict(float)
    per_launch = defaultdict(set)
    with Path(path).open() as f:
        rows = csv.reader(f)
        for header in rows:
            if "Metric Name" in header and "Metric Value" in header:
                break
        else:
            raise ValueError("missing Nsight Compute CSV header")
        for row in rows:
            if len(row) != len(header):
                continue
            data = dict(zip(header, row))
            name = data["Metric Name"]
            if name not in NVIDIA_WEIGHT and name not in NVIDIA_BYTES:
                continue
            key = (data.get("Process ID"), data.get("ID"), data.get("Device"))
            if name in per_launch[key]:
                raise ValueError(f"duplicate Nsight metric {key} {name}")
            per_launch[key].add(name)
            values[name] += number(data["Metric Value"])
            # Raw CSV uses base units, not the UI's auto-scaled units.
            if name in NVIDIA_BYTES and data.get("Metric Unit", "").lower() not in ("byte","bytes",""):
                raise ValueError(f"unexpected unit: {data}")
    for metrics in per_launch.values():
        require_metrics(metrics, [*NVIDIA_WEIGHT, *NVIDIA_BYTES])
    require_metrics(values, [*NVIDIA_WEIGHT, *NVIDIA_BYTES])
    return sum(values[k] * w for k,w in NVIDIA_WEIGHT.items()), sum(values[k] for k in NVIDIA_BYTES)


def amd(path, expected_regions):
    sums = defaultdict(float)
    dispatches = defaultdict(set)
    signatures = defaultdict(list)
    files = sorted(Path(path).rglob("*counter_collection.csv"))
    if not files:
        raise ValueError("no ROCprofiler counters found")
    for file in files:
        prefix = file.name.split("counter_collection.csv")[0]
        marker = file.with_name(prefix + "marker_api_trace.csv")
        if not marker.exists():
            raise ValueError(f"missing marker trace for {file}")
        with marker.open() as f:
            intervals = [(int(r["Start_Timestamp"]), int(r["End_Timestamp"]))
                         for r in csv.DictReader(f) if r["Function"] == "LOITS_MEASURE"]
        if len(intervals) != expected_regions:
            raise ValueError(f"{marker}: expected {expected_regions} measured ranges, got {len(intervals)}")
        with file.open() as f:
            for r in csv.DictReader(f):
                start, end = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
                if not any(lo <= start and end <= hi for lo, hi in intervals):
                    continue
                name = r["Counter_Name"].removesuffix("_sum")
                if name not in AMD_WEIGHT and name not in AMD_MEMORY:
                    continue
                key = (r["Dispatch_Id"], r["Agent_Id"])
                if key in dispatches[name]:
                    raise ValueError(f"duplicate AMD counter {name} {key}")
                dispatches[name].add(key)
                signatures[name].append((r.get("Kernel_Name"), r.get("Grid_Size"), r.get("Workgroup_Size")))
                sums[name] += number(r["Counter_Value"])
    require_metrics(sums, [*AMD_WEIGHT, *AMD_MEMORY])
    # Separate counter passes can use different dispatch IDs but must cover the same count.
    if len({tuple(v) for v in signatures.values()}) != 1:
        raise ValueError("AMD counter passes disagree on measured dispatch sequence")
    r, r32, bubble, w, w64 = (sums[k] for k in AMD_MEMORY)
    if r < r32 + bubble or w < w64:
        raise ValueError("inconsistent gfx942 memory counters")
    traffic = 128*bubble + 32*r32 + 64*(r-bubble-r32) + 32*(w-w64) + 64*w64
    return sum(sums[k]*v for k,v in AMD_WEIGHT.items()), traffic


def intel(path):
    # Advisor's installed survey_gpu.py prints accumulated values per compute task.
    rows = []
    current = {}
    for line in Path(path).read_text().splitlines():
        if "Instruction Mix Dataset" in line:
            break
        if re.fullmatch(r"=+", line.strip()):
            if current:
                rows.append(current)
                current = {}
            continue
        m = re.match(r"^\s*(\w+?)_+\s*:\s*(.*?)\s*$", line)
        if m:
            current[m[1]] = m[2]
    if current:
        rows.append(current)
    fp, traffic, kernels = 0.0, 0.0, 0
    for row in rows:
        if "computing_task" not in row:
            continue
        flop = row.get("gpu_compute_performance_gflop")
        data = row.get("gpu_memory_data_transferred_gb")
        if row.get("computing_task_purpose", "").lower() == "compute":
            if flop is None or data is None:
                raise ValueError(f"missing GPU metrics: {row['computing_task']}")
        if flop is not None and data is not None:
            fp += number(flop) * 1e9
            traffic += number(data) * 1e9
            kernels += 1
    if not kernels:
        raise ValueError("no Intel Advisor GPU metrics found; inspect survey_gpu.py output")
    return fp, traffic
