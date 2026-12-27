# JPDC figures and tables

The existing manuscript workflow diagram remains Figure 1. The PyTorch/JAX timing comparison is presented in Tables 4 and 5.

| Figure | Files | Layout |
| --- | --- | --- |
| 2 | 02_workflow_breakdown/workflow.png | LOITS, generator and discriminator across four systems; legend in the x-label row |
| 3 | 03_fixed_resource/runtime.png | Single logarithmic axis with internal legend |
| 4 | 04_cpu_scaling/strong.png, weak.png | Separate strong/weak scaling plots with internal legends |
| 5 | 05_loits_breakdown/loits_breakdown.png | Original stacked breakdown, compressed layout |
| Appendix | appendix/cpu_smt.png | CPU SMT sensitivity with internal legend |

Tables 1–7 and appendix A1–A5 are LaTeX fragments using `booktabs`.

## Reproduction

```bash
make plots
# or
python -m plotting.plot_all
```

Requires Python, NumPy and Matplotlib. The final benchmark data are versioned directly under `results/training/`, `results/workload/`, and `results/inductor_inspection/`. The formatted SLOC/token counts are in `results/paper_metrics/final_sloc.csv`. Figures are generated as 400-DPI PNGs in `results/plots/figures/`; LaTeX fragments are generated in `results/plots/tables/`. Use `--input` to supply another complete results directory and `--output` to change the output directory. The theoretical roofline quantities and GEMM microbenchmark timings are the previously used model and reported measurements.

All end-to-end statistics use 20 measured iterations after five warmups. Fixed CPU results use 64 hardware threads, with serial C++ at one thread. For Figure 2, both forward calls and the generator backward stages are assigned to LOITS and subtracted from their enclosing GAN steps. The two profiled steps account for over 99% of the profiled iteration in every displayed configuration. Profiled values are not normalized by uninstrumented runtimes.
