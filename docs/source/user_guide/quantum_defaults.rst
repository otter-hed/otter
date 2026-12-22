Quantum SCF defaults
====================

To calculate the electronic structure of aluminium, specify the element,
mass density in g/cm³ and electron temperature in eV. Omitting ``Ti_ev``
skips the ion structure calculation.

.. code-block:: python

   import otter

   plasma = otter.Plasma(formula="Al", rho_g_cc=8.1, Te_ev=1.0)
   result = plasma.solve()
   aa = result["electronic"]["species"][0]["result"]
   print("Density tail model =", aa["meta"]["b3_tail_model"])
   print("Continuum cutoff =", aa["stage2_cont_e_max_final"], "Ha")

The full calculation includes the central nucleus. The external calculation
removes it and holds the chemical potential and background electron density
at their full-system values. Subtracting the external electron density from
the full density gives the pseudoatom density
(:cite:t:`StarrettSaumon2014`, Eq. (8)).

The table lists the defaults for a fresh calculation. See
:class:`otter.electronic.FullExternalConfig` for all average-atom settings.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Step
     - Default settings
   * - Initialization
     - The quantum model (``electronic_model="qm"``) uses Dirac exchange
       (``xc_model="dirac"``). The full calculation starts from a Thomas–Fermi
       potential (``initial_potential="tf"``) and runs up to five coarse
       iterations. The external calculation starts from zero potential
       (``ext_initial_potential="zero"``).
   * - Radial grid
     - The grid has 4096 points equally spaced in :math:`\sqrt{r}`.
       The box extends to :math:`15R_g`, where
       :math:`R_g=\max(R_{\rm WS},0.8\,a_0)`. Continuum propagation normally
       ends at :math:`7R_g`. The nominal matching window extends
       from :math:`5.95R_g` to :math:`7R_g`.
   * - Bound states
     - The solver expands the basis as needed, up to 128 radial states per
       angular momentum channel and :math:`\ell=128`
       (``bound_auto_max_states`` and ``bound_auto_l_max``).
   * - Continuum grid
     - Adaptive integration starts at :math:`10^{-6}` Ha with 100 base points
       spaced in :math:`\sqrt{E}` and extra logarithmic points near zero.
       In stage 2, the cutoff depends on the previous chemical potential
       and electron temperature. The cutoff is at least 7 Ha. The tolerance
       for the endpoint occupation and the omitted ideal electron density
       relative to the background is ``cont_stage2_e_max_occ_tol=1e-5``.
   * - Energy integration
     - Stage 1 uses bisection. Stage 2 uses adaptive Simpson integration
       (``cont_e_tol=0.002``, ``cont_e_max_depth=10``, ``cont_dE_min=0.01`` Ha).
       Only the full calculation searches for resonances in partial waves
       with :math:`\ell\geq 1`. Otter compares four- and eight-point Gauss
       rules in each confirmed resonance window.
   * - External continuum
     - The external calculation uses the final full-system cutoff.
       It selects integration nodes from the unweighted spectrum and includes
       Fermi–Dirac occupations in the density integral. Both calculations
       include the analytic free-electron contribution from the remaining
       partial waves (``cont_free_completion=True``).
   * - B3 density tail
     - Stage 1 uses a three-column fit (``b3_tail_stage1_model="full"``).
       Stage 2 and the external calculation use the five-column fit with
       linear response. The input default ``b3_tail_model="five_column"``
       appears as ``"response_linear"`` in the result metadata.
       The fit starts at :math:`5.5R_g` with a local width of
       :math:`0.6R_{\rm WS}` and an upper limit of :math:`6.5R_g`.
   * - Potential mixing
     - Both calculations use Eyert mixing with up to five previous
       steps and a regularization weight of :math:`5\times10^{-4}`.
       The mixing factors are ``scf_mix=0.30`` and ``ext_scf_mix=0.25``,
       respectively. In stage 2 and the external calculation,
       ``scf_tail_response=True`` preconditions the potential residual.
   * - SCF convergence
     - In stage 2 and the external calculation, the relative changes in
       density and potential must both stay below :math:`10^{-6}` for
       three consecutive iterations (``scf_convergence_steps=3``).
       For the full calculation, ``mu_charge_tol`` limits the error in
       electron count to :math:`10^{-8}`. Brent's method uses a tolerance
       of ``mu_xtol=1e-10`` Ha for the chemical potential.

The three-column fit is based on :cite:t:`StarrettSaumon2014`, Appendix B,
Eq. (B3). See :doc:`/experimental/response_tail` for Otter's five-column
extension and the potential preconditioner. The mixing update follows
:cite:t:`StarrettEtAl2019`, Eqs. (59)–(63), based on :cite:t:`Eyert1996`.

.. rubric:: Threshold-state recovery

During the first neutral stage-2 solve, Otter can restart early when
an orbital repeatedly crosses the continuum threshold. In the last eight
iterations, the orbital must be present in the bound spectrum at least
three times and absent at least three times. Each appearance must be
numerically unresolved. At least four crossings are required, including
one on the latest iteration, which must fail the SCF convergence test.

For this restart, Otter matches the affected channel to the exterior
solution and extends continuum propagation to the box boundary. It reduces
``cont_e_min`` and ``cont_dE_min`` to at most :math:`10^{-10}` Ha while
keeping ``cont_e_tol`` and the default SCF convergence criteria unchanged.

See :doc:`/experimental/initial_potentials` for starting potentials and
:doc:`/experimental/continuum_spectra` for resonance detection and integration.

Mixture parallelism
-------------------

For mixtures, :meth:`otter.Plasma.solve` uses one process per species and
one continuum worker per process by default.
In :doc:`parameter grids <parameter_grids>`, workers process separate grid
points and evaluate the species at each point sequentially.
