import argparse
import csv
from pathlib import Path


def roofline_rows(h200="sxm", cdf_points=10):
    # Peak vector FP64 and decimal TB/s, not matrix/tensor throughput.
    # PVC: nominal full-package peak and bandwidth divided by two for one tile.
    devices = [
        ("H200 " + h200.upper(), 34.0 if h200 == "sxm" else 30.0, 4.8,
         "https://www.nvidia.com/en-us/data-center/h200/"),
        ("MI300A", 61.3, 5.3, "https://www.amd.com/en/products/specifications/accelerators.html"),
        ("PVC 1550 (one tile)", 52.0 / 2, 3.2768 / 2,
         "https://www.intel.com/content/www/us/en/products/sku/232873/intel-data-center-gpu-max-1550/specifications.html; https://www.tomshardware.com/news/intel-fires-up-xeon-max-cpus-gpus-to-rival-amd-nvidia"),
    ]
    # Per event, per observable. Model the explicit interpolation, not GAN.
    # Useful bytes assume the cell-level CDF/bin arrays and accumulators are cached.
    # The no-reuse model counts source-level loads, not measured DRAM traffic.
    stages = [
        ("interpolation", 7, 18, 18 + 8 * (cdf_points + 5)),
        ("interpolation VJP", 15, 26, 26 + 32),
    ]
    for device, peak, bandwidth, source in devices:
        for stage, flops, useful, no_reuse in stages:
            for model, bytes_per_event in (("cached_cell_data", useful), ("no_cell_data_reuse", no_reuse)):
                intensity = flops / bytes_per_event
                yield dict(device=device, stage=stage, model=model, cdf_points=cdf_points,
                           peak_vector_fp64_tflops=peak, peak_bandwidth_tb_s=bandwidth,
                           ridge_flop_per_byte=peak / bandwidth, fp64_flops_per_event=flops,
                           modeled_bytes_per_event=bytes_per_event, intensity_flop_per_byte=intensity,
                           ideal_ceiling_tflops=min(peak, bandwidth * intensity), source=source)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--h200", choices=("sxm", "nvl"), required=True)
    parser.add_argument("--cdf-points", type=int, default=10)
    parser.add_argument("--output", default="results/paper_metrics/roofline.csv")
    args = parser.parse_args()
    if args.cdf_points < 2:
        parser.error("at least two CDF points are required")
    rows = list(roofline_rows(args.h200, args.cdf_points))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
