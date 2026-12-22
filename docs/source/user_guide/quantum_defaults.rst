Quantum SCF defaults
====================

For a fresh single-species calculation, set the element, electron temperature
and mass density in :class:`otter.Plasma`. Pass average-atom
options by their :class:`otter.electronic.FullExternalConfig` field names in
``aa_overrides``. For example, this selects the original three-column B3 fit:

.. code-block:: python

   import otter

   plasma = otter.Plasma(
       formula="Al", rho_g_cc=8.1, Te_ev=1.0,
       aa_overrides={"b3_tail_model": "three_column"},
   )
   result = plasma.solve()
   aa = result["electronic"]["species"][0]["result"]
   print(aa["meta"]["b3_tail_model"], aa["stage2_cont_e_max_final"])

For a direct electronic calculation, pass the same field as a keyword:
``FullExternalConfig("Al", 1.0, 8.1, b3_tail_model="three_column")``.
Omit the override to use the defaults below. The full system contains the
nucleus. The external system uses the full solution's chemical potential
and background density. Their density difference gives the pseudoatom density.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Step
     - Configuration and meaning
   * - Model and start
     - ``electronic_model="qm"``, ``xc_model="dirac"``. Full starts from
       ``initial_potential="tf"``, with up to five coarse quantum iterations
       (``stage1_max_iter=5``). External starts from ``ext_initial_potential="zero"``.
       Alternative starts are ``"coulomb"`` for full and ``"tf"`` for external.
   * - Radial grid
     - ``n_points=4096``, equally spaced in :math:`\sqrt r`.
       ``geometry_r_ws_floor_bohr=0.8`` gives :math:`R_g=\max(R_{\rm WS},0.8\,a_0)`.
       ``rmax_mult=15`` sets the box radius in units of :math:`R_g`.
       ``cont_rmax_mult`` resolves to 7 for ordinary B3 propagation.
       The radial match for continuum normalization and phase shifts starts at
       ``cont_match_r_cut_frac=0.85`` of the propagation radius and spans
       ``cont_match_width_frac=0.15`` of it, giving :math:`5.95 R_g \le r \le 7 R_g`
       for the ordinary solve.
   * - Bound states
     - ``bound_basis_mode="auto"`` and ``bound_auto_expand=True``.
       Shell capacities can grow on each SCF potential. ``bound_auto_max_states=128``
       limits radial slots per channel and ``bound_auto_l_max=128`` limits angular momentum.
   * - Continuum mesh
     - ``cont_energy_mode="adaptive"``, ``cont_n_e_base=100``,
       ``cont_e_base_grid="sqrt"``, ``cont_e_min=1e-6`` Ha.
       ``cont_near_zero_log_grid=True`` adds threshold samples. The main-stage
       Fermi-tail cutoff uses ``cont_stage2_e_max_mode="prev_mu_fd"``,
       ``cont_stage2_e_max_occ_tol=1e-5`` and ``cont_stage2_e_max_floor=7`` Ha.
   * - Full continuum and resonances
     - ``cont_adaptive_mode_stage1="bisection"`` and
       ``cont_adaptive_mode_stage2="simpson"``. Ordinary Simpson intervals use
       ``cont_e_tol=0.002``, ``cont_e_max_depth=10`` and ``cont_dE_min=0.01`` Ha.
       ``cont_resonance_search=True`` checks full-system partial waves with
       :math:`l\ge1` for a well and an outer barrier. Confirmed peaks use
       checked Gauss4/8 integration with separate refinement limits.
       Explicit ``"phase-root"`` selects the comparison method.
   * - External continuum
     - The separate external quantum SCF uses the full cutoff. Its Simpson
       nodes are selected from the scattering spectrum before Fermi–Dirac
       weighting. The density integral includes the occupation factor at the
       full-system chemical potential. Resonance searches apply only to full. ``cont_free_completion``
       resolves to true for QM and adds the analytic free partial-wave
       remainder. ``cont_origin_points=0`` uses the ordinary origin start.
   * - Density tail
     - ``b3_tail_stage1_model="full"`` selects the original B3 for coarse
       preparation. The main full and external fits use ``b3_tail_model="five_column"``
       (recorded as ``"response_linear"``). ``ext_b3_tail_model=None`` inherits
       the main choice. ``b3_r_cut_mult`` and ``b3_r_fit_max_mult`` resolve to
       5.5 and 6.5 in units of :math:`R_g`. The local fit width is
       ``b3_tail_local_fit_width_mult=0.6`` in units of :math:`R_{\rm WS}`.
   * - Potential update
     - ``scf_tail_response=True`` screens the potential correction using the
       outer density response before mixing in the main B3 stages.
       ``scf_mixing_scheme`` and ``ext_mixing_scheme`` default to ``"eyert"``,
       with histories ``scf_mixing_m=5``, ``ext_mixing_m=5`` and mixing
       factors ``scf_mix=0.30``, ``ext_scf_mix=0.25``. The regularization
       weights are ``scf_mixing_w0=5e-4`` and ``ext_mixing_w0=5e-4``.
   * - SCF and chemical potential
     - ``scf_dn_tol``, ``scf_dv_tol``, ``ext_scf_dn_tol`` and
       ``ext_scf_dv_tol`` all default to :math:`10^{-6}`.
       ``scf_convergence_steps`` resolves to three consecutive passes for QM.
       The neutral full root uses ``mu_xtol=1e-10`` Ha in chemical potential
       and ``mu_charge_tol=1e-8`` electrons in charge.
   * - Recovery
     - ``scf_stagnation_recovery=True``, ``threshold_state_refine_retry=True``
       and ``scf_resonance_retry_tf=True`` enable separate retries for stalled
       SCF, an unresolved threshold state and an eligible rejected peak window.
       In the first neutral stage-2 SCF, four or more crossings of the same
       unresolved orbital in eight steps can trigger a cold retry. Each side
       must occur at least three times, with a crossing on the latest failed
       step. The retry uses exterior matching for the affected channel and
       preserves the requested ``cont_e_tol`` while reducing ``cont_e_min`` and
       ``cont_dE_min`` to at most :math:`10^{-10}` Ha. Set
       ``scf_stagnation_recovery=False`` to disable early termination.
       Recovery can change the actual mesh or propagation radius. The finite-box
       pseudoatom charge relative to the nuclear charge is a diagnostic.

The three-column tail follows :cite:t:`StarrettSaumon2014`, Appendix B,
Eq. (B3). Otter extends the fit for the five-column model and uses its own
:doc:`tail-response preconditioner </experimental/response_tail>`. The Eyert
history update follows :cite:t:`StarrettEtAl2019`, Eqs. (59)–(63), based on
:cite:t:`Eyert1996`. Otter uses a radially weighted, normalized SVD solve for
the quantum history coefficients.

See :doc:`/experimental/initial_potentials` for supplied potentials and
:doc:`/experimental/continuum_spectra` for peak detection, quadrature and DOS
exports. The :doc:`carbon example </benchmarks/gen_benchmarks/plot_carbon_resonance_dos>`
compares the occupied electron count on coarse and resolved peak grids.

Mixture parallelism
-------------------

Mixtures use one process per species. Set ``species_parallel_jobs=1`` to
run species serially. Each QM solve uses one continuum worker by default.
Increasing ``cont_n_jobs`` in ``aa_overrides`` multiplies the worker count
across concurrent species. See :doc:`parameter_grids` for parallel scans.
