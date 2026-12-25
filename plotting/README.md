# Plotting

Benchmark files are under `results/training/<site>/<experiment>/`.
`training_*.csv` contains clean, synchronized iteration timings.
`regions_*.csv` contains separately synchronized LOITS component profiles.
The fixed-resource figure uses profile percentages and clean runtime bars;
strong and weak scaling use clean iteration timings.

```bash
make plots
```

Figures are written to `results/plots/`. The script also accepts explicit
input/output paths. See the top-level [README](../README.md).
