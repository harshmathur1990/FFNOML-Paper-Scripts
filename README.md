# FFNOML paper scripts

Analyses, studies and figures for the FFNO papers. The code they use (the FFNO network, its service, FFNOInversion.jl
and the static inputs) is in the FFNOML repository; this repository holds only what produced results.

These files moved here from FFNOML at commit f8b9566, with their paths unchanged, so their references to each other
still hold. Earlier history is in FFNOML.

## Running

```bash
source env.sh            # FFNOML_DIR (default: ../FFNOML) and PYTHONPATH
```

Python scripts import FFNOML modules (`config`, `pipeline`, ...) through `PYTHONPATH`; scripts that run FFNOML's
`pipeline.py` do so in `$FFNOML_DIR`. Julia scripts find FFNOInversion.jl and the atoms through `FFNOML_DIR`. Many run
scripts name absolute paths on the institute's disks (data under `/mn/stornext/d9/data/harshm/data`).

## Contents

| Path | What |
| --- | --- |
| `make_paper_plots.py`, `errorplots.py`, `compare_population_models.py`, `Compare.ipynb`, `Plotting.ipynb` | Population scores and paper figures |
| `paper_figures/` | The FNOML-Paper figures from the zaug models, with the scripts that run them; `gnn_table2/` the graph-network table |
| `generate_ffno_schematic_matplotlib.py`, `scripts/generate_patch_training_animation.py`, `docs/media`, `scripts/docs` | Architecture schematic and the patch-training animation |
| `scripts/learning_curve*`, `scripts/preflight_learning_curve.py`, `scripts/submit_learning_curve.py`, `scripts/population_error_diagnostic.py` | Learning-curve experiments and checkpoint scoring |
| `uq/`, `scripts/uq_*` | Uncertainty study (error atlas, MC dropout, fine-tuning branches, spectral errors) |
| `response_run/` | Column responses, tangents, FALC and RH comparisons, viewing-angle checks, mixed regions |
| `stokes_validation/` | Full-Stokes synthesis against the paper's RH 1.5D Stokes (en024048): atoms, damping, FFNO-population V and B∥ maps |
| `figures/` | Figure scripts: synthesis maps, FALC, column response, viewing angle |
| `scripts/plot_velocity_maps.py` | Intensity maps at Doppler offsets |
| `compute_muspel_lte.jl`, `validate_multi3d_dep_loading.jl` | Muspel LTE populations; check of MULTI3D departure-coefficient loading |
| `diagnostics/`, `output/` | Investigation notes and rendered PDFs |
| `docs/` | Plans, reports and the paper draft |
