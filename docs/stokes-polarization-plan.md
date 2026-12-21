# Full Stokes (Zeeman) synthesis and inversion in FFNOML: phased implementation plan (20 Dec 2026)

Goal: Stokes I, Q, U, V of Zeeman-split lines in FFNOML's synthesis, with exact JVP/VJP for LM inversions of B, in
every geometry (columns, inclined views, cameras, spherical rays). Scope: Zeeman effect, LS coupling, field-free
populations (the FFNO is unchanged). Out of scope: Hanle, atomic polarization, PRD, and Paschen-Back (not wanted,
also for hydrogen).

## Decisions so far

- Native in FFNOML, with its own adjoints, like the Kurucz lines. Muspel's upstream `stokes` branch (tiagopereira,
  not in the fork) is a reference only: it has no derivatives, is disk-centre 1D only, replaces Muspel's `Atmosphere`
  type and conflicts with the fork's main (types.jl, lte.jl). Its LS Zeeman patterns, Stokes profiles and
  DELO-linear solver are ported and cross-checked.
- Hydrogen: the trick of ApJL 987 L39 (2025), section 2. FFNO n-level populations are redistributed to nlj
  sublevels, n_nlj = n_n g_nlj / 2n², and each fine-structure component is Zeeman-split in LS. Cut at n <= 5 (the FFNO
  has no n = 6): Lyα-δ, Hα, Hβ, Hγ, Paα, Paβ, Brα.
- **Hydrogen follows tiago2** (the FFNO's training atom):
  - line centres from tiago2's n energies, plus the NIST fine-structure offsets of each sublevel from its n's
    g-weighted mean;
  - component f = tiago2's n-line f x exact hydrogenic branching (the sums equal tiago2's to 1e-3 or better);
  - tiago2's per-line broadening (natural, linear Stark Sutton, Unsöld), Lyα/Lyβ Doppler profiles and continuum.
- The HydrogenAtom repo's 36-level atom is not used: its f-values are wrong (every lower-P1/2 component doubled,
  Paschen/Brackett off further: line sums +18 to +28%). Its 10-level atom is correct, and is what the paper used.

## Reference data

`data/ffnoml/stokes_reference/en024048_hion_multi3d_rh_stokes/` (81 GB, the paper's supplementary output):
MULTI3D 6-level populations of the enhanced-network snapshot and RH 1.5D Stokes at μ = 1 (Hα with the 10-level atom,
Ca II 8542 with a 6-level atom, Fe I 6173 from Kurucz data in LTE), all field-free.

## Phases (each: code, tests, full regression, one commit; acceptance before the next)

1. **Line data and Zeeman patterns.**
   - LS quantum numbers: FFNO atom labels (Ca II "CA II 3P6 4P 2PO 3/2"), an optional explicit `lande` key, Kurucz
     gfall Landé columns (the reader stops before them today).
   - The hydrogen fine-structure atom (YAML, n <= 5, 25 sublevels + continuum, each with its tiago2 parent), built by a
     script from tiago2 + NIST offsets + exact hydrogenic branching; and the redistribution layer (linear; its
     adjoint sends Σ_j (g_j / 2n²) n̄_j to the FFNO).
   - Zeeman patterns (port of Muspel's LS code).
   - Tests: patterns against Muspel and textbook triplets (g_eff of Fe I 6302, Ca II 8542); f sum rule against tiago2;
     redistribution derivative against finite differences.
2. **Polarized opacity.** Seven absorption-matrix terms (η_I, η_Q, η_U, η_V, ρ_Q, ρ_U, ρ_V) and four emissivities per
   line model (FFNO transitions with a Voigt profile, Kurucz LTE, the Muspel line model); the Faraday-Voigt profile;
   the continuum stays scalar. Tests: B = 0 gives today's χ and η; symmetries (V odd in B∥, Q to U under 45°).
3. **Field geometry.** B projected on each ray (B∥ = n·B, B⊥ and its azimuth) against a defined Q/U reference:
   fixed for inclined views, the camera's sky axes (roll rotates Q/U), a per-ray frame for spherical rays (their ray
   atmosphere then carries B). Tests: rotation of the frame rotates Q/U exactly.
4. **Polarized formal solver.** A 4x4 DELO solver of the same order as today's scalar solver (the default), so that
   B = 0 gives today's Stokes I bit for bit; the scheme is a configuration option, with room for others (DELO-Bezier,
   as RH) behind the same interface. Generic over `Real`, so the JVP comes through the existing dual numbers. Columns,
   cameras, spherical rays. Tests: B = 0 equality, thermalised limit, Muspel `stokes` agreement, weak-field V.
5. **Adjoints.** Hand-written VJP of the 4x4 solver and of the polarized opacities; Kurucz derivative seeds gain B.
   Tests: JVP and VJP against finite differences; dot-product test JVP·VJP.
6. **Plumbing.** Remove the I-only guards (IO.jl, multi-camera runtime, docs), outputs with Q, U, V, four-Stokes
   observations and weights, Stokes-aware normalisation.
7. **Validation.**
   - Reproduce the paper's RH Stokes from its MULTI3D populations: Hα with the 10-level atom as RH used it, Ca II 8542,
     Fe I 6173 (agreement to RH's interpolation level).
   - Then the tiago2-anchored hydrogen atom: the difference from the RH run must come only from the atom differences
     (centres, damping, broadening), quantified.
   - FFNO populations in place of MULTI3D's: Stokes V and weak-field B∥ maps against the paper's.
   - A 1.5D LM inversion of B from synthetic FALC Stokes with a known field; then en024048-scale timing.

## Settled (20 Dec 2026)

- Linear Stark: FFNOML keeps its Sutton linear Stark for hydrogen, also when reproducing the paper's RH run; the
  difference from RH's treatment is expected to be small (as seen before).
- Solver: today's scalar solver's order by default, a configuration option to change it.
- No Paschen-Back, for hydrogen either.

## Phase 6 decisions (21 Dec 2026)

- `[physics] formal_solver` = "scalar" | "delo-linear". Default: delo-linear when the observation/outputs ask for Q, U or
  V, scalar for Stokes I alone (today's runs bit for bit). Q/U/V with "scalar" is an error. "delo-linear" with Stokes I
  alone is the option for Zeeman-split I (fitting B from I).
- FFNO lines without Landé factors in a Stokes run: unsplit (η_I only) with a warning naming them, as Kurucz lines.
- One commit for all routes: columns, multi-camera datasets, spherical views, docs and example configs.

## Phase 7 results (21 Dec 2026; scripts in `stokes_validation/`)

- Step 1: FFNOML reproduces the paper's RH IQUV from the same inputs once the atomic data match (Hα I rms 0.6%, V peaks
  0.98; Ca 8542 I 2%, V 1.00). Differences found: the hydrogen linear Stark constant (FFNOML, Muspel and MULTI3D use
  4π·0.425 times RH's), the paper's Ca van der Waals 0.71 x RH's `CaII.atom`, Fe abundance and log gf, Muspel's
  continuum 1.5-2.7% above RH's. The linear Stark of the "Settled" note is therefore not small against RH (it doubles
  the photospheric Hα damping), but it is MULTI3D's, so FFNOML keeps it.
- Step 2: the tiago2 fine-structure atom against the paper's atom: Hα wings +1.7% (van der Waals), core 1.0006, centre
  3 mÅ, polarization peaks within 1%.
- Step 3: zaug FFNO populations (full 504 x 504), Stokes on every 4th column: weak-field B∥ against RH, Hα corr 0.995
  slope 0.97, Ca 8542 corr 0.984 slope 0.99.
- Step 4 (1.5D LM inversion of B) dropped.
