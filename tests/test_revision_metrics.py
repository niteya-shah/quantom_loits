import math

from experiment_utils import compilation_counts
from roofline import roofline_rows
from source_metrics import python_tokens


def test_lexical_tokens_ignore_identifier_length_and_layout():
    assert len(list(python_tokens("a = b + c\n"))) == 5
    assert len(list(python_tokens("event_count = weight_x + weight_q # comment\n"))) == 5


def test_compilation_log_phases(tmp_path):
    path = tmp_path / "diagnostics.log"
    path.write_text(
        "QUANTOM_PHASE warmup\n"
        "WARNING Compiling jit(dense_events) with global shapes\n"
        "QUANTOM_PHASE measurement\n"
        "WARNING Compiling jit(dense_events) with global shapes\n"
        "WARNING Compiling jit(gather) with global shapes\n"
        "QUANTOM_PHASE complete\n"
    )
    data = compilation_counts(path, "jax")
    assert data["warmup_compile_events"] == 1
    assert data["measurement_compile_events"] == 2
    assert data["measurement_region_compile_events"] == 1
    assert data["measurement_repeat_region_compile_events"] == 1
    path.write_text("QUANTOM_PHASE measurement\nRecompiling function generate in foo.py\nQUANTOM_PHASE complete\n")
    assert compilation_counts(path, "torch")["measurement_recompile_events"] == 1


def test_roofline_is_theoretical_and_single_tile():
    data = list(roofline_rows("sxm"))
    pvc = next(row for row in data if row["device"].startswith("PVC"))
    assert math.isclose(pvc["peak_vector_fp64_tflops"], 26)
    assert math.isclose(pvc["peak_bandwidth_tb_s"], 1.6384)
    assert all(row["ideal_ceiling_tflops"] <= row["peak_vector_fp64_tflops"] for row in data)
