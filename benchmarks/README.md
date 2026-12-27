# Benchmark regression outputs

This directory contains compact regression outputs for the `relx2c-prop`
command-line benchmark. They were generated with PySCF and the package source
in `src/relx2c_prop/`.

## Files

- `benchmark_quick.log` and `benchmarks_quick.json`: quick benchmark for the
  OH radical at x2c-SVPall, reproducing the full UHF-X2C magnetic hyperfine
  expectation `Q_zz = 5.2592122661729136e-5 a.u.` and the expected negligible
  PSO contraction for a real UHF density.
- `benchmark_full.log` and `benchmarks_full.json`: full benchmark adding the
  GHF-X2C spin--orbit/Kramers hyperfine tensor and the comparison with the
  four-component DHF reference.
- `example_oh_uhf_hyperfine.log`: plain-text output of
  `examples/example_oh_uhf_hyperfine.py`.

Regenerate the regression outputs from the repository root with:

```bash
PYTHONPATH=src python -m relx2c_prop.benchmark
PYTHONPATH=src python -m relx2c_prop.benchmark --full
```

The full production computation archive (input geometries, raw JSON/CSV/log
files, DIRAC outputs, and scripts used for the manuscript tables and figures)
is not included in the public repository; it is available from the
corresponding author on reasonable request.
