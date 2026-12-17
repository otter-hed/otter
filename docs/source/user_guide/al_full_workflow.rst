Complete Al 1 eV workflow
=========================

The :doc:`aluminium example <../gen_examples/plot_al_full_workflow>` calculates
electronic and ionic structure at 8.1 g/cm³ and :math:`T_e=T_i=1` eV. It gives

* the finite-temperature bound-level table;
* unweighted bound-state wavefunctions, orbital electron densities and
  orbital form factors;
* electron densities for the full and external systems, the continuum states,
  the ionic partition, the pseudoatom and the screening cloud;
* full/external effective potentials and their nuclear, Hartree, and
  exchange-correlation components;
* :math:`q(k)=n_{\rm scr}(k)` and
  :math:`f(k)=n_{\rm ion}(k)`;
* electron--ion and ion--ion potentials in real and reciprocal space,
  shown on symmetric logarithmic axes;
* the final :math:`g_{ii}(r)`, :math:`S_{ii}(k)` and Rayleigh weight
  :math:`|f(k)+q(k)|^2 S_{ii}(k)`.

Running the example performs the full/external and QOZ/HNC calculations
and writes a portable state. Its five figures show the orbitals, electronic
densities and potentials, bound and continuum DOS, pair interactions, and
ionic correlations with the Rayleigh weight.

Call ``main(export_slide_figures=True)`` to save three additional figures (PNG and
vector PDF) to ``benchmarks/outputs/al_full_workflow_1ev/figures``:
``al_full_workflow_electronic_densities``, ``al_full_workflow_gii``, and
``al_full_workflow_sii``. These exports use the same calculated state and are
disabled by default.

Choosing the outer density fit
------------------------------

Use ``b3_tail_model="five_column"`` (default form) or
``b3_tail_model="three_column"`` in ``FullExternalConfig`` to select the B3
matching formula for the full and external densities. In
``PlasmaWorkflowConfig``, pass the same setting through
``aa_overrides={"b3_tail_model": "three_column"}``. Both choices use the same
SCF mixing controls. See :doc:`../experimental/response_tail` for the formulas.

Confirming QM SCF convergence
-----------------------------

QM full and external SCF require three consecutive passes of their stopping
conditions by default. Both branches use density and potential change
tolerances of :math:`10^{-6}`. ``FullExternalConfig.scf_convergence_steps``
controls the confirmation count; the direct KS interface calls it
``KSDTFConfig.convergence_steps``. The separate TF solver retains its own
stopping policy.

Only a failed density or potential change test resets the count. Both
quantities are dimensionless relative radial L1 changes between consecutive
iterates:

.. math::

   d_n=\frac{\int|n_i-n_{i-1}|\,dr}
                 {\max(\int|n_{i-1}|\,dr,10^{-12})},\qquad
   d_v=\frac{\int|V_i-V_{i-1}|\,dr}
                 {\max(\int|V_{i-1}|\,dr,10^{-12})}.

Both must be finite and strictly below their configured tolerances. The count
is recorded in ``scf_convergence_steps`` and the running streak in each SCF
history row. Reusing a full result with fewer recorded confirmations than
requested is rejected.

Potential-map residuals, matching windows, source/PA charges, B3 constraints
and final preconditioning state are separate diagnostics. Their failure does
not change an otherwise satisfied dn/dv convergence flag. Final-refresh
diagnostics also preserve that flag. SCF convergence alone therefore does
not certify spectral accuracy, charge conservation or model validity.
An error that prevents density evaluation is reported as a calculation
failure, not as a measured failure of the dn/dv stopping test.

Full and external potentials share the zero at infinite radius and the same
chemical potential (:cite:`StarrettSaumon2014`, Eqs. (4)--(7)). A residual
source charge gives a finite-box Coulomb tail. The external loop retains
that potential: subtracting its value at the outer boundary while holding
the chemical potential fixed would change the electron occupations.

Chemical-potential root controls have separate units. ``mu_xtol`` sets
Brent's position tolerance in Ha; ``mu_charge_tol`` sets the permitted
electron-count residual. Their high-level defaults are :math:`10^{-10}` Ha
and :math:`10^{-8}` electrons. The direct KS interface calls the charge
control ``mu_tol``. Previously Brent interpreted ``mu_tol`` as a position
tolerance, so direct callers should set ``mu_xtol`` for that purpose.

Every returned neutral root must satisfy its charge tolerance. A
position-converged Brent root that fails this check receives one cached
refinement; unresolved roots raise an error. These controls do not change
the density/potential SCF stopping criteria or establish full-space
pseudoatom neutrality. Requested and used tolerances and the resulting
charge residual are recorded in ``mu_root_diagnostics`` of the KS result.

Repeated passes protect against isolated crossings of the stopping thresholds.
They do not establish convergence with respect to the radial grid, energy
quadrature, partial-wave basis, or outer matching domain, and do not override
an ``unresolved`` shallow-state diagnostic. The neutral full solver's final
density refresh is also not three additional SCF iterations.

The native AA result reports ``pa_charge_residual = q_pa_all - Z`` separately.
Pseudoatom neutrality requires :math:`\int n^{\rm PA}(r)\,d^3r=Z`
(:cite:`StarrettSaumon2014`, Eq. (9)). A converged SCF map alone does not
bound this integral error; the continuum energy range and B3 matching radius
must also resolve the required charge accuracy.

The neutral-full return path records the refreshed density’s Poisson/XC
map residual in ``final_state_map_error``. This diagnostic does not revoke
the dn/dv convergence decision.

Checking electronic inputs for ion structure
--------------------------------------------

SCF convergence and electronic-result eligibility are separate. Production
mixture roots/caches and QOZ/HNC input checks reject an explicitly invalid
full continuum matching window or a saturated bound search. QOZ/HNC also
rejects an explicitly invalid matching window recorded for the external
potential used to calculate its returned density. Missing legacy markers
remain unknown and do not by themselves cause rejection; their absence is
not a certificate of accuracy.

In the native free-reference path, the matching-window check asks whether
enough contiguous radial samples satisfy the configured small-potential
criterion, ``abs(V_eff) <= match_v_tol``, within the continuum propagation
domain. These samples are used to match the numerical scattering solution
to its reference functions. This check does not establish energy or angular
quadrature convergence and does not change the SCF stopping rule.

The separate external solver stores the input check in
``ext_status["continuum_matching_window_ext_valid"]``. Its
``continuum_matching_window_ext_output_valid`` field describes the new
potential candidate, which is not the potential used for the returned
density. That candidate check, earlier iteration failures and raw map
residuals remain diagnostics. They do not create additional acceptance
thresholds. Explicit ``allow_unconverged_aa=True`` still permits a diagnostic
QOZ/HNC continuation; it does not repair the electronic state.

SCF history regularization
--------------------------

The history update follows :cite:t:`StarrettEtAl2019`, Eqs. (59)–(62).
The full and external QM mixers normalize their radially weighted residual
histories, then solve for the coefficients by regularized least squares
using SVD. ``scf_mixing_w0`` and ``ext_mixing_w0`` are dimensionless relative
regularization weights; the direct KS interface calls this ``mixing_w0``.
The regularized normal-matrix condition number is bounded by :math:`10^8`.
Negligible columns are excluded, and a failed finite solve falls back to
linear mixing. Values tuned for older, unnormalized mixers may need adjustment.

Full and external SCF step safeguards reject a loss of the interacting-continuum
matching window. History between valid, actually evaluated potentials survives
a damped step; an invalid evaluated input clears it. A change from screened
preconditioning to ordinary Poisson, or a new SCF invocation, also resets the
history. These changes do not relax convergence or shallow-state acceptance
conditions. Observables sensitive to small residual density errors, especially
the low-:math:`k` effective potential, still require tolerance checks.

Continuum energy cutoff
-----------------------

The quantum continuum density is an energy integral weighted by the
Fermi--Dirac occupation (:cite:`StarrettSaumon2014`, Eq. (A3)). The
``prev_mu_fd`` policy chooses its upper limit from the current chemical
potential and electron temperature. ``cont_stage2_e_max_occ_tol`` sets
:math:`\epsilon`, with default :math:`10^{-5}`, and requires

.. math::

   f(E_{\max})=\frac{1}{1+\exp[(E_{\max}-\mu)/T_e]}\leq\epsilon.

This gives the lower bound
:math:`E_{\max}\geq\mu+T_e\log[(1-\epsilon)/\epsilon]`.
The solver also applies the configured energy floor and a conservative
bound on the omitted ideal continuum density relative to :math:`n_0`.
The final upper limit can therefore exceed the occupation-only bound.
The external branch uses the final full-branch energy limit.

A smaller :math:`\epsilon` extends the numerical energy integral. It is
independent of the SCF density and potential change tolerances and does not
bound the total pseudoatom charge error or the EOS pressure error. Check
energy-range and radial matching convergence separately.

Bound levels on the radial grid
-------------------------------

For a central potential :math:`V_{\rm eff}`, the reduced orbital
:math:`P=rR` obeys the radial Schrödinger equation
(:cite:`StarrettSaumon2014`, p. 40, Eq. A4). On a uniform grid in
:math:`x=\sqrt r` (Eq. B1), setting :math:`P=\sqrt{x}\,u` removes the
first derivative. In atomic units,

.. math::

   -\tfrac12 u''(x) + W V u = E W u,\qquad
   W=4x^2,\qquad V=V_{\rm eff}+\frac{3/32+\ell(\ell+1)/2}{x^4}.

The uniform-grid stencil of :cite:t:`PillaiGoglioWalker2012` (p. 1017,
Eqs. 2–4) averages the entire source :math:`2W(V-E)u` at three adjacent
points. Let :math:`A` denote the second difference divided by the squared
grid spacing and :math:`B` the average with weights :math:`(1,10,1)/12`.
Applying this stencil to the transformed equation gives

.. math::

   (-A/2 + B W V)u = E B W u.

The order matters because :math:`W` varies across the stencil. Otter uses
:math:`z=Wu` to obtain a symmetric positive definite mass matrix.
The resulting eigenproblem is

.. math::

   \left(-\tfrac12 A W^{-1} + B V\right)z = E B z,\qquad z=Wu.

For :math:`V_{\rm eff}=-Z/r+O(1)`, regularity requires
:math:`P\propto r^{\ell+1}[1-Zr/(\ell+1)+O(r^2)]`.
Otter uses this logarithmic slope of :math:`P/r^{\ell+1}` to relate the
first two retained samples before solving for the energy. The inner
radius is positive and can be set independently of the grid spacing.
The finite box imposes :math:`P(r_{\max})=0`. Check core levels by varying
the radial spacing and shallow levels by varying the outer radius.

Continuum waves and phases
--------------------------

At fixed positive energy the same equation gives :math:`u''=-g u`, with
:math:`g_i=8r_i(E-V_{{\rm eff},i})-[4\ell(\ell+1)+3/4]/r_i`.
Writing :math:`q_i=(\Delta x)^2g_i/12`, the Numerov average gives

.. math::

   (1+q_{i+1})u_{i+1}=2(1-5q_i)u_i-(1+q_{i-1})u_{i-1}.

The default :doc:`regular start </experimental/regular_origin>` uses the
same first centered row as the bound solver. In a free outer region,
Otter fits :math:`P=\sqrt{x}\,u` to :math:`a\,krj_\ell(kr)+b\,kry_\ell(kr)`
with :math:`k=\sqrt{2E}`. Since the irregular basis tends to minus the
cosine, the phase is :math:`\operatorname{atan2}(-b,a)` modulo :math:`\pi`.
The continuum density is integrated over energy
(:cite:t:`StarrettSaumon2014`, p. 40, Eq. A3). In atomic units
:math:`E=k^2/2`, hence :math:`dE=k\,dk`. Dividing a momentum-normalized
wave by :math:`\sqrt{k}` gives the energy-normalized wave
(:cite:t:`StarrettEtAl2019`, p. 52, Eq. 23, with Otter's phase convention).
The target amplitude is :math:`\sqrt{a^2+b^2}=\sqrt{2/(\pi k)}`.
The fit requires a valid free matching interval.

Completing the bound basis
--------------------------

In ``bound_basis_mode="auto"``, neutral-atom shell filling and
``bound_auto_n_pad`` / ``bound_auto_l_pad`` determine the initial search size.
With the default ``bound_auto_expand=True``, every QM bound solve enlarges a
channel when its last requested radial level still has negative energy. It
also adds angular channels until the highest channel has no negative level.
Growth uses the same potential and precedes occupations, charge neutrality
and density construction, so newly found levels participate in the SCF.

``bound_basis_l_list`` and ``bound_basis_n_states_by_l`` report the capacities
actually used. ``bound_auto_search`` records whether capacity was checked and
which expansions occurred. ``resolved_bound_basis()`` on the input config
continues to return the initial proposal. The input object is not changed.

``bound_auto_max_states=128`` limits the radial slots per angular channel;
``bound_auto_l_max=128`` limits the highest searched angular momentum. These
are safety limits: exhaustion raises an error instead of returning a
truncated automatic result. The radial grid also limits the number of
available eigenvectors. Increase a limit only with sufficient resources.

Explicit manual bases (including explicit ``l_list`` or non-default
``n_states``) retain fixed capacities. ``bound_auto_expand=False`` reproduces
the former fixed shell-based proposal for controlled comparisons. Direct
``KSDTFConfig`` calls also keep explicit capacities unless expansion is
enabled.

When adding the external solution, ``full_result_init`` reuses the full
state's levels, orbitals, occupations and densities together. Supply the
complete result of ``solve_full_only``. The QM workflow checks the recorded
``meta["bound_solver"]`` and requires an automatic capacity check when
automatic expansion is enabled. For an older or incomplete result, pass
its potential and grid as ``v_full_init`` and ``v_full_init_r`` to run a
fresh full SCF.

This completes the negative spectrum found on the current finite radial
grid. It does not establish convergence with box size or grid spacing, nor
does it replace the separate shallow-level check below. Continuum resonance
and energy integration controls are unchanged.

Checking for missing shallow levels
-----------------------------------

QM full calculations default to ``bound_spectrum_check=True``. After SCF,
an independent zero-tail pole scout checks every configured bound angular
channel, including channels with no finite-box negative eigenvalue. It uses
the same exterior-matching machinery as the bound refinement
(:cite:t:`WilsonEtAl2006`, Appendix A.4, pp. 677–678, and
:cite:t:`StarrettEtAl2019`, p. 52, Eqs. 21–22).
The search covers a finite binding window, at least :math:`\kappa R\leq5`.

A missing candidate marks the threshold representation ``unresolved`` and
triggers a full-SCF retry with exterior matching and a common bound/continuum
potential domain. Candidates require an asymptotic potential before they can
enter the orbital basis. Failed recovery prevents normal QOZ continuation.

``bound_state_diagnostics["spectrum_check"]`` records the searched window,
angular channels and candidates. ``no_additional_pole_in_window`` means only
that this finite sign-change search found no additional pole; it does not
establish convergence outside that window. The diagnostic and final-map
residual are included in the convergence metadata of minimal state exports.

WS boundary and numerical geometry
----------------------------------

Direct KS solves and the high-level AA workflow default to
``exact_ws_boundary_quadrature=True``. Charge integration uses cached
cubic-spline weights through the partial cell at the physical
:math:`R_{\rm WS}`, not just the last inner node.
For the sharp ion-sphere background, the full and external potentials use
the analytic cavity at that same radius. A correlated SC background remains
sampled and is not replaced by a sharp sphere. This follows the boundary and
neutrality definitions in :cite:`StarrettSaumon2014`, Eqs. (1), (3), (4).

This choice does not change :math:`R_{\rm geometry}`, the outer grid, or B3
radii. For an explicit comparison to sampled quadrature, set the option to
``False`` (or put it in ``aa_overrides`` when using a plasma workflow).
``meta["ws_charge_quadrature"]`` and
``meta["ion_sphere_background_quadrature"]`` record the applied policy.
An existing full result with different or missing WS-policy metadata must
be recomputed before external-only reuse with this quadrature policy.

The returned external potential is the input used to evaluate the returned
external density. A pending mixed update has not been evaluated and is not
returned. The external ``map_err`` reports the unmixed potential-map residual;
it is a diagnostic, not an additional SCF stopping condition.

If the initial quantum energy interval cannot supply the WS electron count,
the solver increases its upper limit and repeats the same potential evaluation.
The existing retry budget bounds this recovery; a failed root is never used
for a new SCF update. ``stage1_continuum_energy_retries`` and
``continuum_energy_retries`` record the initialization and final-stage recovery.
Strict chemical-potential bounds and electron-count tolerances are preserved.
