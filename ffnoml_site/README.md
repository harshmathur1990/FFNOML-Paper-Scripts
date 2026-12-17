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

## Running on our machines with the released scripts

FFNOML's scripts are generic; everything about our machines is here.

- **Olivia:** `olivia_site.sh` is the site file of FFNOML's `submit_slurm.sh` and `run_slurm_inversion.sbatch` (it holds
  what `run_olivia_inversion.sbatch`, its login preflight and `olivia_runtime_environment.sh` set):

  ```bash
  repo=/cluster/projects/nn2834k/harshm/FFNOML
  FFNO_SITE_ENV=/cluster/projects/nn2834k/harshm/FFNOML-Paper-Scripts/ffnoml_site/olivia_site.sh \
  FFNOML_RUN_DIR="$run" FFNO_INVERSION_CONFIG="$run/inversion.toml" \
    bash "$repo/FFNOInversion.jl/scripts/submit_slurm.sh" [--nodes=... --time=...]
  ```

  Its defaults are the former 8 nodes x 4 GPUs, two ranks of 128 threads per node, 24 h; options on the command line
  override them. One difference from before: MPI.jl's mpiexec is `srun --mpi=pmix --exact --cpu-bind=cores` (no
  `--cpus-per-task=2`).
- **The regression at ITA:** `REGRESSION_ENV=.../ffnoml_site/ita_regression.env ./run_regression.sh OUTPUT_DIR` (the old
  hosts: hyades14, eagle7, eagle9; the Python and runtime parts on eagle7 GPUs 1-4, never GPU 0).
- **Olivia-only scripts** (`FFNOInversion.jl/scripts/*olivia*`, `run_hyades_*`, `scripts/run_olivia_service_vs_ffnonet.sbatch`,
  `train_gpu.sh`, `predict_gpu.sh`, `run_script_regression.sh`, `tests/test_olivia_case_outcomes.py`): the acceptance chain
  (bootstrap, setup and runtime-test jobs), the population-tangent and column-response jobs, the hyades launcher of
  MPI ranks with the service on eagle, and the training jobs. They find the package from their own location: copy them
  to the same path in an FFNOML checkout to use them. They use the release's names (`FFNO_PACKAGE_DIR`, `runtime_*`
  probes, `RUNTIME_*_OK` markers) and have not been run since the rename.
- `examples/inversion_run/` keeps the old guides and `olivia_runtime_environment.sh` for reference; `olivia_site.sh`
  replaces the latter.
