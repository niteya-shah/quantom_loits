import csv
import tempfile
import unittest
from pathlib import Path

from . import counters, intel


class CounterTests(unittest.TestCase):
    def write(self, name, value):
        p = Path(self.temp.name)/name
        p.write_text(value)
        return p

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def test_cpu(self):
        events = ["fp_ret_sse_avx_ops.all",
                  *(f"amd_df/dram_channel_data_controller_{i}/" for i in (2,3,4,5))]
        p = self.write("perf", "".join(f"S{s};1;10;;{e};100;100.00;\n"
                                      for s in range(2) for e in events))
        self.assertEqual(counters.cpu(p), (20,5120))
        p.write_text(p.read_text().replace("100.00","50.00"))
        with self.assertRaises(ValueError):
            counters.cpu(p)

    def test_nvidia(self):
        p = self.write("ncu", "ID,Process ID,Device,Metric Name,Metric Unit,Metric Value\n"+
            "".join(f"1,42,0,{m},{'byte' if m in counters.NVIDIA_BYTES else 'inst'},10\n"
                    for m in [*counters.NVIDIA_WEIGHT,*counters.NVIDIA_BYTES]))
        self.assertEqual(counters.nvidia(p), (80,20))

    def test_amd(self):
        self.write("71_marker_api_trace.csv","Function,Start_Timestamp,End_Timestamp\nLOITS_MEASURE,100,200\n")
        rows = ["Dispatch_Id,Agent_Id,Counter_Name,Counter_Value,Start_Timestamp,End_Timestamp\n"]
        for m in counters.AMD_WEIGHT:
            rows.append(f"1,1,{m},10,120,150\n")
            rows.append(f"2,1,{m},100000,10,20\n")
        for m,v in zip(counters.AMD_MEMORY,[100,20,10,100,30]):
            rows.append(f"1,1,{m},{v},120,150\n")
        self.write("71_counter_collection.csv","".join(rows))
        self.assertEqual(counters.amd(self.temp.name,1), (6400,10560))

    def test_intel(self):
        p = self.write("advisor","Main GPU Dataset\n====\ncomputing_task____: kernel\n"
                       "computing_task_purpose____: Compute\n"
                       "gpu_compute_performance_gflop___: 0.2\n"
                       "gpu_memory_data_transferred_gb___: 0.3\n====\n"
                       "Instruction Mix Dataset\n")
        self.assertEqual(counters.intel(p), (2e8,3e8))

    def test_unitrace(self):
        p = self.write("ComputeBasic.metrics.1.csv",
                       "\n=== Device #0 Metrics ===\n\n"
                       "Kernel,GlobalInstanceId,GPU_MEMORY_BYTE_READ[bytes],GPU_MEMORY_BYTE_WRITE[bytes],ReportError\n"
                       '"kernel<int, double>",1,2048,512,0\n'
                       "kernel2,2,512,1024,0\n")
        self.assertEqual(intel.hbm(self.temp.name), 4096)
        p.write_text(p.read_text().replace("512,1024,0", "512,1024,1"))
        with self.assertRaises(ValueError):
            intel.hbm(self.temp.name)

    def test_gtpin(self):
        p = self.write("simdprof.txt", "LOITS_FP32_FLOPS: 10\n"
                       "LOITS_FP64_FLOPS: 200\nLOITS_GTPIN_ERRORS: 0\n")
        self.assertEqual(intel.flops(self.temp.name), (10, 200))
        p.write_text(p.read_text().replace("ERRORS: 0", "ERRORS: 1"))
        with self.assertRaises(ValueError):
            intel.flops(self.temp.name)


if __name__ == "__main__":
    unittest.main()
