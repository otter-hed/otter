# Changelog

This project follows [Semantic Versioning](https://semver.org/). Changes that
have not yet been released are collected under “Unreleased”.

## Unreleased

### 0.4.6

- **Breaking API change.** Use `otter.Plasma(...).solve()` for pure elements
  and mixtures. This replaces `PlasmaWorkflowConfig`, `run_formula_workflow`
  and `solve_plasma_workflow`. The module is now `otter.plasma`.
- Pass all inputs by name. Use `Te_ev` for the electron temperature and
  `Ti_ev` for the ion temperature. Omit `Ti_ev` for electronic structure
  alone. Numerical defaults, result keys and saved field names are unchanged.
- Use `formula="Al"` or a formula with fractional counts such as `"CH1.36"`.
  A blank formula raises `ValueError`.
- Pass `result["electronic"]` to `plasma.solve_from_electronic()` to reuse
  an electronic state. For a mixture, `plasma.prepare_qoz()` returns a
  `PreparedQOZ` for scans over ion temperature. Missing electronic fields
  raise `ValueError`.
- Use `otter.experimental.solve_sc_feedback` for self-consistent ion feedback.
- Ion-structure benchmark archives record the settings used for the solve.
  Saving stops if the result lacks those settings.

- Align HNC convergence checks and the last residual with the returned pair
  correlations when a solver restores an earlier iterate. Continuation stages
  also report the last attempted residual separately.
- Preserve the configured continuum tolerance `cont_e_tol` during threshold
  recovery. The near-zero grid and minimum interval width still refine.
- Detect repeated losses of an unresolved bound orbital during neutral QM
  self-consistency. Retry with exterior matching in the affected angular
  channel before spending more iterations on energy quadrature alone.
- `Plasma.solve()` uses one process per species by default for mixtures.
  Set `species_parallel_backend="thread"` to keep the previous behavior
  or `species_parallel_jobs=1` to run serially.
- Show mixture SCF residuals by species, including in debug mode. Keep
  converged results visible, identify the selected state after a retry,
  and label redirected logs by species and stage.
- Solve the mixture common chemical potential with a table of converged
  average-atom states. Reuse the accepted full states for the external
  calculation and group full spectra by element in the terminal.
- Check species identity, cell volumes, native screening charges and the
  common chemical potential when resuming mixtures. Enforce the requested
  mixture and HNC tolerances and require full potential strength for
  production mixture results.
- Reject nested continuum and bound-table workers in parameter grids,
  including per-species overrides. Use `run_grid(..., workers=...)` for
  parallel grid points. The obsolete AA key `n_jobs` is rejected at setup.
- Keep midpoint refinement for converged resonance integrals. At its depth
  limit, allow one extra split at a discrete matching-window boundary and
  require both subintervals to meet the original error tolerance.
- Require the bound solver identifier `numerov-bw-regular` for direct
  reuse of QM full states. Recompute older states or pass their potential
  using `v_full_init`.
- Correct the radial weighting and inner boundary in the average-atom
  Numerov solver. Bound energies, continuum amplitudes, scattering phases
  and self-consistent densities can change. Recompute cached continuum
  states when changing the nuclear charge or inner boundary settings.
- Keep the full-atom orbitals, occupations and potential consistent when
  solving the external atom or restarting at fixed chemical potential.
  Quantum restarts with `full_result_init` require compatible orbitals
  and a matching `meta["bound_solver"]`. To reuse an older potential,
  pass it through `v_full_init` and solve the full atom again.
- Remove the experimental `bound_rmax` and `bound_rmax_mult` options.
  Omit these keywords. Bound and continuum states now share the physical
  radial grid.
- Refresh the electronic benchmarks and examples. The Al orbital plots
  use a consistent sign convention without changing the stored wavefunctions.
  The CH₂ benchmark reports updated HNC residuals separately from the
  archived HNC and molecular dynamics comparison.

### 0.4.5

- Use partial-wave scattering phase shifts to locate narrow resonances in
  the full atom and integrate their occupied weight. Report the total and
  partial-wave Wigner–Seitz continuum density of states (DOS), peak energies
  and widths. For carbon at 1 eV and 1 g/cm³, energy and momentum integration
  both give 1.864 electrons in the p-resonance window (0.0001–0.0020 Ha).
- Initialize the full atom with a screened Thomas–Fermi potential before
  the five quantum preiterations. The external calculation starts from zero.
- Reconstruct the outer electron density of both systems from the local
  linear density response and a five-column B3 fit. Otter adds two
  inverse-square oscillatory terms for matching at finite radius.
  [Density-tail equations and sources](docs/source/experimental/response_tail.rst)
- Before Eyert mixing, precondition the potential update in both systems
  using the Hartree potential induced by the outer density response.
- Expand the bound-state basis on each self-consistent potential. Increase
  radial capacity when a channel fills and extend the angular momentum
  search while additional channels support bound states.

### 0.4.1

- Refresh gallery and benchmark presentation assets from default-AA
  calculations, including ion-structure MD recalculations. Document
  numerical scope and remaining hot-state charge limitations. Fix the
  Schörner MD result metadata after a successful trajectory.
- Compute the carbon ionization scan through its benchmark runner. The example
  gallery shares that benchmark figure and links to the full comparison.
- Use a fixed 0.01 fs CH2 MD timestep instead of the thermal-displacement cap.
  Other maintained MD comparisons enforce a 0.01 fs minimum while preserving
  their physical equilibration and sampling durations. Validate each trajectory
  before accepting its results.

- Separate the external Hartree and ion--electron correlation potentials in
  QM SC result reporting. Use the resampled correlation potential applied by
  the solver, including when reusing a full result. Total potentials,
  densities and SCF updates are unchanged.
- Compare electron--ion and ion--ion potentials in real and reciprocal space
  in the single-species example and Al gallery. Symmetric logarithmic axes
  preserve both signs and the unscaled potential values.

- Add an optional bitmap layout for LAMMPS pair tables, keeping the existing
  linear layout as the default. Preserve the exported potential and analytic
  Coulomb contribution. Document separate timestep, trajectory-duration and
  active-table convergence checks, with the published C and CH DFT-MD
  timesteps as reference values.

- Tighten the external QM SCF density and potential tolerances to the full
  branch defaults of 1e-5. Require three consecutive passes of all existing
  QM SCF gates by default, including the direct KS interface. Preserve the
  separate TF stopping policy and reject reuse of full states with too few
  recorded confirmations. The continuum cutoff and radial defaults are
  unchanged.

- Pass the actual final full-system continuum energy cutoff to the external
  AA solve, including fixed-chemical-potential calculations and cutoff retries.
  Record it in KS results and fixed-mu histories; reject retained states
  without a recorded cutoff instead of substituting the initial value,
  including fixed mode when charge recovery may have raised that value.
  Validate scalar metadata and document the evaluated limits and their
  distinction from radial and global-charge convergence.

- Preserve the shared infinite-radius potential zero in the fixed-chemical-
  potential external AA solve. Subtracting the finite-box tail potential
  changed occupations relative to the full system and biased pseudoatom
  charge. Numerical defaults and charge acceptance thresholds are unchanged.

- Export electron--ion potentials `v_ei_k` and `v_ei_r` in HDF5 parameter
  grids with species axes, units and coordinate references. Reciprocal-space
  potentials use the common k grid; radial potentials retain per-state r
  grids by default, with an optional common r grid. Preserve existing output
  selections and validate potential coordinates on resume. Add the missing
  `v_ei_r` unit to portable NPZ metadata.

### 0.4.0

- Guard standalone external SCF potential updates against loss of the
  interacting-continuum matching window. Require valid evaluated and accepted
  windows and an unmixed map residual below the existing potential tolerance,
  preventing false convergence on a free-wave substitute or a blocked step.
  Physical models, numerical defaults, and ionic charge checks are unchanged.

- Use the final refreshed SCF broadening parameter for orbital pressure weights,
  densities and form factors. The last iteration-history value could differ,
  making the orbital sum inconsistent with the final total ionic density.
  Energies, wavefunctions, total densities and total spectra are unchanged;
  no orbital renormalization is applied. Legacy gamma fallbacks are retained.

- Adopt Julian Lütgert's HDF5 layout revisions in `otter_grid_v2`: group
  run records under `diagnostics`, store scalar unit strings, attach fixed
  species fractions to `axis/elements`, and group paired orbital quantum
  numbers under `axis/orbitals`. Retain an explicit `orbitals_present` mask
  and each spectrum's `k_path`. Solver settings and spectra are unchanged.
- Write the energy unit as `hartree` for unit-aware readers such as JaXRTS;
  accept the legacy `Ha` label when reading units. Energy values are unchanged.
- Validate species fractions, orbital dimensions and diagnostic records
  before resuming. Document v1 reading and v2 paths; cross-version/source
  resume remains disabled, and existing files are never migrated in place.
- Document workflow overrides, the distinction between per-state solver grids
  and the common HDF5 k axis, and unit-aware reading in a separate JaXRTS
  environment.
- Add regressions for four-species radial/angular orbital indexing beyond ten
  levels, zero/out-of-range k rejection and cleanup after partial write failure.
- Record each HDF5 spectrum's k-coordinate dataset explicitly. Validate stored
  coordinates and units before resuming a grid; reject invalid native grids.
  Test common-grid exports for different native lengths and state completion
  orders, including multicomponent spectra and orbital sums.
- Add optional native-grid spectra to HDF5 parameter exports. Retain each
  state's original k, Sii, f and q arrays alongside the common interpolation
  grid, including the smallest solver wave number and its f+q diagnostic.
- Add parallel parameter-grid calculations and optional HDF5 output, based on
  Julian Lütgert's contribution in PR #2. Export spectra on a common physical
  k axis without extrapolation; retain species fractions, units, solver
  settings, code fingerprints and per-state convergence records.
- Index orbitals by physical n and l, with no fixed ten-orbital limit.
  Missing levels have zero form factor, NaN energy and an explicit presence
  mask. Pending and failed states remain distinct from physical zero values.
- Support resuming incomplete grids with configuration and source checks.
  Each worker uses one CPU and writes its SCF progress to a separate log.
  The parent process alone writes the HDF5 file.

- **API change:** workflow ionic profiles retain a species axis for pure
  elements: q/f, radial densities and electron--ion channels use `(Ns, N)`;
  charges and ion number densities use `(Ns,)`; pair fields use `(Ns, Ns, N)`.
  Common electron-response fields remain `(N,)`. Examples, benchmarks and
  Colab support this layout; the state guide documents migration from 0.3.1.
- Add electronic summary vectors and ionic `zstar`/`n_i_aa`. AA-cell densities
  are distinct from bulk partial ion densities. Native AA returns, numerical
  algorithms, defaults and NPZ v5 storage are unchanged. Tests cover one
  through four species, shared array storage, continuation and NPZ equivalence.

- Add a uniform `result["electronic"]["species"]` list for single-species and
  multicomponent workflows, including cached continuation and SC feedback.
  Each entry's `result` aliases the final native AA dictionary, so Zbar, Zstar,
  n0 and profiles use the same access path without copying numerical arrays.
  Legacy result paths remain supported.

- Restore interactive figure windows in the example and benchmark scripts.
  Delegate display to Matplotlib instead of rejecting every backend whose
  name contains `agg` (including the interactive TkAgg and QtAgg backends).
  Saved figures, numerical settings and solver results are unchanged.

## 0.3.1 — 2026-09-10

- Use default numerical controls in both the Al gallery and standalone Colab;
  remove the gallery's extra HNC tolerances. Show partition Zbar and explicit
  Zstar, retain SCF progress and wall time, and test the complete configuration
  for parity.
  Document the same direct charge access for individual mixture species and
  the species-vector fields in standard NPZ exports.

- Expose `zstar` directly in QM/TF AA results and electronic exports. Portable
  exports prefer this value while retaining the n0/n_i fallback for older
  results; mixture values use each AA-cell density, not bulk partial density.
  Clarify export groups, convergence checks, configuration provenance and
  result/metadata access in the state guide. Add the Al Rayleigh-weight panel.
  Do not count disabled external-stage placeholders as an executed AA stage.
  Read nuclear charge from AA metadata when needed to export native TF results.

- Document selective orbital saving/loading and add orbital plots to the Al
  gallery and Colab notebook. Keep plotting code in the examples; use matching
  three-panel layouts, a_B units and electronic-only temperature labels.
  Correct the Al density plot to show n_ion rather than n_bound under that label.

- Expose the final, unweighted KS radial wavefunctions on their bound grid;
  optionally return/display amplitudes multiplied by FD occupation (off by
  default). Reuse existing ion-orbital densities and the QOZ radial transform
  for per-level form factors, with a runnable plotting example. Portable
  orbital exports retain raw wavefunctions and full-grid-transformed form
  factors when available. TF and solver defaults are unchanged.

## 0.3.0 — 2026-09-10

### Release scope

- Consolidate the selective-export and continuum/SCF work as a reviewed
  checkpoint. Default exports remain complete; selective profiles are opt-in.
- Public example and benchmark scripts compute from input parameters. Generated
  Otter NPZ/restart files are not part of the public source distribution.
  HTML uses reviewed figures and recorded output, without running expensive
  calculations during a documentation build. CH2 MD reproduction computes new
  electronic states and pair potentials before invoking LAMMPS.
- Document source-checkout reproduction and all three download formats on
  every gallery page. Downloaded notebooks launch the same file-backed Python
  script using the kernel interpreter, stream progress and propagate failures;
  they do not duplicate process-pool workers in an interactive namespace.
- Fresh Schörner MD reproduction no longer reuses a trajectory just because
  an old LAMMPS log reports completion. It reruns the new pair table; producer
  metadata takes the installed version instead of a hardcoded historical one.
- Refresh the gallery against the September 9 conditioned-SCF campaign, with
  separate SC checks for the latest SC-only zero-tail default. Historical MD
  is retained and labelled; it is not a same-potential validation of newly
  calculated Otter curves. SC feedback remains experimental.

### Final SCF corrections

- Use one consistent ion-sphere background in full and external AA, including
  cancellation of the uniform electronic background before quadrature.
- Normalize multisecant history and bound its conditioning with SVD/ridge
  regularization; retain valid history across safeguarded potential updates,
  but reset it after an invalid continuum matching window. This avoids stalls
  without changing the physical
  density/potential map or relaxing convergence and threshold gates.
- Enable `bound_zero_tail_refine=True` inside quantum SC feedback when the
  user has not specified it. Explicit global/species overrides remain valid;
  ordinary IS and TF defaults and the shallow-state search window are unchanged.

### Added

- Added optional consecutive confirmation of QM SCF convergence with
  `scf_convergence_steps` (`convergence_steps` in `KSDTFConfig`). The default
  remains one; a failed gate resets the streak. Full-result reuse cannot
  claim more confirmations than the saved calculation performed.
- Added an optional one-component Rosenfeld--Ashcroft VMHNC closure with a
  Percus--Yevick hard-sphere reference, variational packing-fraction search,
  strict raw-solution diagnostics, and primary-literature attribution.
- Added a four-panel Johnson et al. (2025) aluminium benchmark comparing
  ordinary HNC, VMHNC, and same-potential LAMMPS MD on the same IS electronic
  states with published 2TTCP, YOCP, and DFT-MD curves.
- Extended the Schörner et al. (2022) aluminium benchmark to compare LDA/PBE
  HNC and VMHNC with direct, same-potential LAMMPS structure factors and the
  corrected published DFT-MD curves.
- Added a reusable one- and multicomponent Otter-to-LAMMPS driver and extended
  the Wünsch beryllium benchmark with VMHNC and same-potential MD, including
  sampling uncertainties and reciprocal-shell reliability metadata.

### Changed

- Reuse grid validation and the energy-independent transformed potential
  within one shallow-bound-state energy scout/root search. Keep the existing
  Numerov recurrence, exterior matching and normalization unchanged; no
  potential or orbital cache is shared between SCF iterations.
- Recover slow bound-state Arnoldi solves with a larger working subspace after
  a bounded initial attempt. Keep the Hamiltonian, shift, eigenpair count and
  tolerance unchanged; never accept partially converged eigenpairs.
- Batch continuum matching-window index searches and select the rightmost
  sufficiently long potential-valid run once per energy. Preserve the scalar
  selector's low-kr relaxation, strict potential-tail criterion and basis
  normalization; no matching plan is carried between SCF potentials.
- Continuum angular retries reuse raw waves already propagated at the same
  energy and potential, and propagate only additional channels. Numerov,
  matching, angular-tail acceptance, SCF tolerances and physical geometry are
  unchanged. No wave cache is carried between SCF iterations.
- Automatic continuum angular selection now tries ``cont_l_max_soft=250``
  (inclusive) by default. Density/transport remainder failures automatically
  recover a larger range; this is not a hard cutoff. Users may change the
  trial limit or disable it with ``None``. Explicit non-``match`` angular
  strategies retain their requested behavior.
- Gallery and benchmark calculations inherit the single-AA worker default
  instead of overriding continuum jobs/shards. Independent state pools remain
  available. Otter-only validation can also regenerate the CH2 benchmark's
  electronic inputs into a separate candidate cache without rerunning MD.
- CH2 split exports retain electronic form factors once per electron
  temperature instead of duplicating them for every ion temperature; the
  audit checks their shapes, aliases and convergence metadata separately
  from each ionic structure file.
- Made ``G_ee_k`` the canonical public key for the electron local-field
  correction in workflow and portable state outputs; ``gee_k`` and
  ``g_ee_k`` remain temporary compatibility aliases.
- Added ``otter_state_v5`` selective export profiles for electronic summaries,
  electronic levels, ion structure, and complete states, with optional data
  groups and backward-compatible loading of earlier state schemas.
- Included compact bound-level energies, occupations, and pressure-ionization
  weights in ``electronic_summary``; ``electronic_levels`` remains a
  compatibility alias.
- Reduced newly generated ion-structure-library archives to the quantities
  used by that benchmark (state/convergence scalars, ``f(k)``, ``q(k)``,
  ``g(r)``, and ``S(k)``), instead of retaining unrelated electronic profiles
  and QOZ intermediates.

### Fixed

- Declare the checkout root and `src` in pytest's import paths so both
  `poetry run pytest` and `python -m pytest` can collect repository helpers.
  Isolated-interpreter regressions cover execution from other directories.
- Guard QM SCF updates against losing an already-valid continuum matching
  window, and reject final states that would use the free-wave window fallback.
  The bounded backtracking preserves the physical map and all existing
  tolerances; it fixes the Be 50-eV, 65-g/cm3 oscillation without relabelling
  a failed SCF. Benchmark failures now retain scalar residual histories and
  recovery diagnostics rather than only a generic exception.
- Experimental SC feedback now tightens QM full-SCF precision only near outer
  convergence or stagnation, retaining stricter user settings. Acceptance also
  checks the unmixed current correlation-potential residual, not only the
  damped update. The new `inner_full_tol_scale` control defaults to `0.01`;
  `None` disables numerical refinement for diagnosis. Ordinary IS/CH2 AA,
  TF, external, spectral and threshold-resolution defaults are unchanged.
  `SCFeedbackConvergenceError` preserves the failed last iterate and history,
  including across process workers, without accepting it as a solution.
- Use the actual WS boundary for neutral-AA charge integration and reporting,
  paired with an analytic sharp IS cavity in full/external potentials, even
  when R_geometry equals R_WS. Correlated SC backgrounds are not replaced.
  `FullExternalConfig.exact_ws_boundary_quadrature=False` exposes sampled
  quadrature for numerical comparison; saved full results with different or
  unrecorded WS quadrature cannot silently be reused under the new policy.
- Retain evanescent continuum partial waves in automatic angular selection.
  A channel whose oscillations start outside the matching window can still
  contribute to the density. Raise the matching-based workload estimate by
  the existing potential-aware turning-point margin; keep the requested
  global angular budget, soft-limit recovery and acceptance gates unchanged.
  Analytic free-density and explicit large-angular-sum regressions cover
  low-energy normalization. This does not by itself resolve every shallow
  bound-state or B3-tail sensitivity.
- Do not infer a continuum phase-root quadrature requirement merely from the
  configured bound-state search range. During domain recovery, preserve the
  requested quadrature unless an actual unresolved high-l threshold triggered
  the retry. Bound search settings and threshold acceptance remain unchanged.
- Hand a persistently stalled initial inner-neutral full-B3 SCF to the existing
  bounded energy/domain recovery instead of exhausting its entire budget.
  Require lack of both best and median residual progress, including the
  unmixed potential-map error. Standalone KS solves and recovery attempts keep
  their budgets; SCF and threshold acceptance criteria are unchanged. Retry
  metadata now records the first-pass iteration count and stop reason.
  ``scf_stagnation_recovery=False`` disables only the early handoff.
- Include rejected angular trials in continuum evaluation-time diagnostics.
  Previously their propagation time was counted but their total time was not.
- Bound the A3 partial-wave work by the density region needed by B3 while
  retaining the propagation/matching box and checking density/transport tails;
  recover the original angular range if the remainder check fails. Raw density
  outside the optimized region is not exported as a converged A3 state sum.
- Preserve accepted Simpson panels during inner-mu continuum-basis reuse
  instead of replacing them with trapezoids on all cached scout nodes. Resolve
  moving Fermi edges with product quadrature, and ignore arbitrary pi phase
  branches without removing physical resonance detection.
- Try one bounded, same-state, same-domain energy refinement before a cold
  expanded-domain retry for near-stationary full-B3 SCF failures. Preserve the
  mixer and acceptance tolerances; unresolved threshold states still take the
  existing spatial/threshold recovery. Numerov propagation is unchanged.
- Energy sharding now dispatches chunks of one global adaptive mesh, including
  global resonance panels. Worker count, shard count, and workload policy no
  longer rebuild different base grids. The single-AA worker default remains 1.
- The automatic continuum energy ceiling bounds the omitted ideal density
  relative to n0 as well as endpoint occupation. Removed the high-level fixed
  150-partial-wave cap, which could underresolve large dilute A3 domains.
  Neither change modifies the bound/free edge or forces a density normalization.
- Cancel the uniform electron/background density before radial integration in
  the analytic ion-sphere path. Its potential, source-charge targets, and saved
  Hartree decomposition now use the same quadrature; a neutral uniform test
  sphere has zero exterior potential independently of box size and grid spacing.
- Made the Appendix-B total-density path, ``b3_tail_target="full"``, the
  self-consistent full-branch default. Newly computed states no longer receive
  a hidden post-SCF total-density reclosure; that path remains available only
  for compatible legacy caches. The explicit ``"cont"`` target is retained
  for diagnostics and historical comparisons.
- Added one fail-closed zero-tail retry for an unresolved threshold state,
  including when it prevents full SCF convergence. During recovery, A3 uses
  the existing bound/SCF domain without changing the B3 handoff or relaxing
  acceptance bounds. Mixture searches retain the refined setup, invalidate
  old spectral samples, and preserve the accepted settings for external AA.
  A state that remains unresolved is still rejected by QOZ.
- The bounded continuum-domain recovery uses ``batch``. Both ``batch`` and
  the repaired ``shard`` now share the serial energy mesh; mixture/external
  continuation preserves the selected recovery domain and numerical settings.
- Extend the bounded A3-domain retry to unconverged full-density B3 SCF even
  when its surviving bound levels are resolved. A resolved orbital is not a
  certificate of SCF convergence. Deep surviving shells do not enlarge the
  shallow-state matching energy window in this recovery path.
- Skip an explicitly disabled stage 1 during cold fixed-mu SC recovery.
  Previously the zero-iteration solver accessed an uninitialized energy cache.
  Recovery now starts the real stage-2 solve from the Coulomb potential at
  the unchanged IS chemical potential, without fabricating a stage-1 result.
- Preserve successful Schörner and Starrett--Saumon candidate states before
  reporting another state's failure. Recompute queues now also inspect
  per-state manifests and unresolved-threshold records after a zero exit code.
  Carbon scan metadata follows the actual continuum-edge default, and cached
  seeds require a matching AA source/configuration fingerprint. Historical
  baselines and their recorded provenance are not rewritten by these changes.

## 0.2.1 - 2026-08-14

### Added

- Expanded ``otter_state_v3`` archives with electronic profiles, orbital
  densities, response functions, QOZ interaction channels, pair potentials,
  structure factors, and calculation metadata.
- Added a Colab introduction and optional Libxc installation extra.

### Changed

- Added a Poetry lock file and one cross-platform `poetry install` path with
  runtime, plotting, tests, documentation, and editable source installation.
- Added package-install smoke tests on all three operating systems and on
  supported CPython release lines.
- Replaced the duplicated quick-start snippets with the canonical
  ``examples/single_species_workflow.py`` example, which now exercises the
  production defaults directly.
- Kept the top-level examples focused on single-species and mixture workflows;
  numerical diagnostics and model studies now live under ``tools``.
- Stabilized mixture roots near pressure ionization and preserved validated
  external-density tails through the final electronic solve.
- Recomputed and promoted all accepted example and benchmark NPZ baselines
  with field inventories and provenance metadata.
- Simplified the software citation and refreshed the example and benchmark
  documentation.

## 0.2.0 - 2026-08-10

### Added

- Unified single-species and mixture AA → pseudoatom → QOZ/HNC workflow.
- Orbital Kohn–Sham and finite-temperature Thomas–Fermi electronic backends.
- Finite-temperature Chabrier (1990) jellium local-field correction.
- Portable, pickle-free `q(k)`, `f(k)`, `g_ij(r)`, and `S_ij(k)` state files.
- Cached, provenance-checked Starrett et al. mixture benchmark.
- Experimental AA ↔ QOZ/HNC self-consistent feedback API.
- Configurable exchange-correlation models, including dependency-free Dirac
  exchange and optional Libxc-backed LDA/PBE functionals with recorded
  software and functional provenance.
- Self-contained capability and scientific-benchmark galleries with
  results-first HTML pages and publication-ready PNG/PDF figures.

### Changed

- Physical Fermi–Dirac bound occupation is the production default.
- Pseudoatom charge closure is enforced on the QOZ/DST lattice.
- HNC production paths reject unconverged or projected nonphysical roots.
- Experimental SC feedback and production state export now fail closed on
  missing convergence status.
- Continuum threshold, phase-shift resonance, weak-bound-state, and B3/Friedel
  tail diagnostics were strengthened.
- Scientific reference datasets now carry explicit source, checksum, rights,
  and redistribution metadata separate from Otter's software license.

## 0.1.0

- Initial Otter project structure and documentation prototype.
