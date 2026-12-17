# FFNOML: site-specific and historical material

Moved out of FFNOML on 17 Dec 2026 for the open-source release: everything about our machines (Olivia, eagle7,
hyades), design notes, plans, reviews, validation reports and benchmark results. Paths are FFNOML's, unchanged.

| Path | What |
|---|---|
| `examples/inversion_run/` | the former run template: `START_HERE.md` (the Olivia guide), `start_here_{eagle7,hyades_eagle,general_hpc,local_cluster_gpu}.md`, `olivia_runtime_environment.sh`, `inversion_lm.toml`, `inversion_cameras.toml` |
| `examples/python_run/`, `examples/runtime_test_run/` | the Python and Olivia runtime-test run templates |
| `FFNOInversion.jl/docs/` | ADRs, the HSEMHS integration, equilibrium adjoint, views, spherical geometry, LM notes, `hyades-batched-lm.md`, `reports/` (including `olivia-runtime-test-guide.md`) |
| `FFNOInversion.jl/configs/bifrost_252_*.toml` | full-map LM configurations with our paths |
| `FFNOInversion.jl/benchmarks/configs`, `results/` | crop21 and solver benchmark configurations and results |
| `FFNOInversion.jl/test/README.md` | the former test guide, with the hyades settings |

To run on Olivia with the release layout: copy `examples/inversion` (or `forward`) of FFNOML, add
`examples/inversion_run/olivia_runtime_environment.sh` from here, and submit with
`FFNOInversion.jl/scripts/submit_olivia_inversion.sh` as in `START_HERE.md`.
