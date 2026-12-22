# Paper figures (FNOML-Paper)

The scripts that make the paper's figures from the `zaug` models. They read the populations and intensities that
`data/ffnoml/analysis/zaug_paper_figs/training_FFNO3D_zscale_expand_lognlte` links (to `models/zaug/pipeline_predictions`),
the Multi3D intensities in `data/ffnoml/reference/multi3d_synthesis`, and the meshes in `data/bifrost_data`.

```bash
PYTHON=~/env/bin/python ./figs_H.sh    # H I figures, the mean spectra of both lines, and nw072100
PYTHON=~/env/bin/python ./figs_CA.sh   # Ca II figures
```

| Figure (label in `aa_example.tex`) | Script | Output |
| --- | --- | --- |
| `fig:popmetrics`, `fig:capopmetrics` | `snm.py` | `zaug_paper_figs/figs/sunnynet_population_metrics_<ATOM>.pdf` |
| `fig:linecore`, `fig:calinecore` | `mpp.py` (`make_line_core_intensity_compare_plots`) | `zaug_paper_figs/figs/line_core_intensity_comparison_<ATOM>_<ATOM>.pdf` |
| `fig:meanspec`, `fig:lineerrorstat` | `stats.py` (`../make_paper_plots.py`) | `zaug_paper_figs/training_FFNO3D_zscale_expand_lognlte/{mean_spectra_H_CA,line_profile_statistics_H_H}.pdf` |
| `fig:zero`, `fig:cazero` | `zero_new.py` (with `mpp.py`) | `zaug_paper_figs/figs/zero_shot_super_resolution_<ATOM>_<ATOM>.pdf` |
| `fig:extended` | `nw072100_extended_full.py` | `zaug_paper_compare/full/figs/extended_nw072100_481_halpha.pdf` |
| `fig:additional`, `tab:additional` | `additional_snapshots.py` (after the steps below) | `zaug_paper_figs/figs/additional_snapshots_line_core.pdf`, `additional_snapshots.json` |
| `fig:falc` | `../figures/falc/native_grid/paper_fig_falc.py` | see its README |
| `fig:ffno_scheme` | `../generate_ffno_schematic_matplotlib.py` | |
| `tab:gnn`, `app:gnn` | `gnn_table2/` (README there) | `models/gnn_ffnoml_6x6/pipeline_predictions/table2_gnn.tex` |

The paper's `images/` holds copies of these outputs, with `_s0957` appended to the names of all but the nw072100, FAL-C
and schematic figures.

`mpp.py` is the `make_paper_plots.py` of the `zaug` figures: four snapshots with cbh24 957 in place of en024031, the line
core at wavelength index 50, and one intensity range and colour bar per simulation (1st to 99th percentile of both maps).

## Additional snapshots (nw072100 695, sw072050 70)

The FFNO populations come from the FFNOInversion forward runs in `data/ffnoml/runtime/forward_nw072100_695_cpu_20261205`
and `forward_sw072050_70_stride3_20261204` (zaug checkpoints), the references from Viggo Hansteen's Multi3D H I runs and
RH 1.5D Ca II syntheses in `/mn/stornext/d19/RoCS/viggoh/3d/{nw072100_alt,sw072050}/thick`. In order:

1. `additional_snapshots_pops.py`: H I population errors on the shared columns and the Multi3D heights.
2. `make_additional_snapshot_inputs.py`: Forward.jl inputs on the Multi3D grids (`bifrost_data/nw072100/695m3d`,
   `sw072050/70m3d`, with `H/out_pop` linking the Multi3D populations).
3. `make_additional_snapshot_ffno_pops.py`: the FFNO populations on the same columns and heights for Forward.jl ML mode.
4. `additional_snapshots_forward.sh` (on a hyades host): Forward.jl H-alpha from both population sets.
5. `additional_snapshots.py`: line-core NMAE and the figure.
