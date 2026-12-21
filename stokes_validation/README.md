# Full-Stokes validation against the paper's RH run (phase 7)

Checks of FFNOML's Zeeman synthesis (branch `stokes-polarization`) against the RH 1.5D Stokes of Mathur et al. 2025,
ApJL 987, L39, on the en024048 snapshot. Plan and phases: `docs/stokes-polarization-plan.md`.

The reference data (the RH atmosphere, MULTI3D's and the paper's populations, RH's IQUV) are in
`/mn/stornext/d9/data/harshm/data/ffnoml/stokes_reference/en024048_hion_multi3d_rh_stokes/`; the runs and outputs of 21
Dec 2026 in `/mn/stornext/d9/data/harshm/data/ffnoml/analysis/stokes_plan_20261220/phase7/rh_repro/`. The scripts expect
that layout: the run directory holds `inputs/`, `outputs/`, `figures/` and these files, `step2/` and `step3/` beside them.

## Step 1: the paper's inputs, RH's atoms

- `inspect_reference.py`: units, populations and profiles of the reference files.
- `prepare_inputs.py OUT STRIDE [atmosphere]`: every STRIDE-th column (depth 0-466, as RH used): the atmosphere
  (z per column, T, v, B, nₑ, RH's hydrogen populations), given populations (MULTI3D's H sublevels summed to n, the
  paper's 1.5D RH Ca II) and RH's IQUV. `extract_extra.py`: RH's log τ₅₀₀ and continuum emissivity.
- `convert_rh_atoms.py`: RH atom files (the paper's 10-level H atom, RH's `CaII.atom`) to FFNOML atoms with RH's line
  data; the H atom is a sublevel atom on `atom.h6_tiago2.yaml`. `kurucz_fe6173.list`: Fe I 6173 from Kurucz's gf2600.pos.
- `forward.toml`, `model_factory.jl`, `run.sh`: Hα, Ca II 8542, Fe I 6173 IQUV on 32 x 32 columns. `compare_rh.py`.
- `continuum_check.jl`, `continuum_check2.jl`: continuum opacity, source function and τ₅₀₀ against RH's.
- `damping_check.jl`, `damping_terms.jl`, `damping_check2.jl`: the Voigt damping and its terms against RH's `a_voigt`.
- `forward_matched.toml`: RH's linear Stark constant and the paper's Ca van der Waals; `forward_fe_rh.toml`,
  `compare_fe.py`: Fe abundance and log gf as RH's.

Result: FFNOML gives RH's profiles once the atomic data match (Hα I rms 0.6%, V peaks 0.98; Ca 8542 I 2%, V 1.00). The
differences were atomic data: the linear Stark constant of hydrogen (FFNOML, Muspel and MULTI3D's `LinearStarkH` use
4π·0.425 times RH's `StarkLinear`), the paper's Ca run having 0.71 x the van der Waals of RH's `CaII.atom`, the Fe
abundance (7.50 vs 7.44) and log gf, and Muspel's continuum opacity (1.5-2.7% above RH's).

## Step 2: the tiago2 fine-structure atom

`step2/make_step_atoms.py` builds atoms between the paper's atom and `atom.h_fs_tiago2.yaml`, one Hα ingredient at a
time; `run_step2.sh` with `forward_step2_*.toml` synthesizes each; `step2/attribute.py` attributes the differences.
Result: wings +1.7% (van der Waals: tiago2's Unsöld vs RH's Barklem), core and polarization peaks within 1%, centre 3 mÅ.

## Step 3: FFNO populations

`step3/run_ffno_full.sh` (`forward_ffno_full.toml`): the zaug FFNO on the full 504 x 504 atmosphere, service on the CPUs
of six hyades nodes, fixed population mesh. `step3/extract_ffno_pops.py` takes every 4th column; `forward_m3d.toml` and
`forward_ffno.toml` synthesize IQUV there with the production atoms; `step3/compare_maps.py` compares V and weak-field
B∥ maps with RH's. Result: B∥ vs RH, Hα corr 0.995 slope 0.97, Ca 8542 corr 0.984 slope 0.99.
