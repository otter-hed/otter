Continuum phases and spectra
============================

``compute_continuum_spectrum`` evaluates a fixed radial potential on an
independently refined energy grid. It does not repeat SCF or modify the
electronic state. This experimental interface supports a free reference;
angular and radial convergence remain separate requirements.

Calculating a spectrum
----------------------

For an existing electronic workflow result:

.. code-block:: python

   import numpy as np
   from otter import compute_electronic_spectrum

   aa = result["electronic"]["species"][0]["result"]
   spectrum = compute_electronic_spectrum(
       aa, np.linspace(0.001, 0.02, 17),
       l_max=12,
       max_energy_step_ha=1e-4,
       radii_bohr=(aa["r_ws"], 2 * aa["r_ws"]),
   )
   energy = spectrum["energy_ha"]
   finite_radius_dos = spectrum["spectrum_per_ha"]
   bound_energy = spectrum["bound_energy_ha"]
   bound_weight = spectrum["bound_weights"]
   labels = spectrum["bound_labels"]

This interface requires a converged full QM state with resolved bound levels
or no bound levels, retained bound wavefunctions and a valid free-reference
window. For a potential array without bound-state data, call
``compute_continuum_spectrum`` directly. Neither interface runs SCF.

The energy interval and resolution above are illustrative. Halve
``max_energy_step_ha`` and tighten ``phase_tol_rad`` to compare peak positions,
heights and spectral weights. Tighten ``spectrum_tol`` separately: a smooth
phase does not imply a resolved threshold DOS. Increase ``l_max`` and check the matching
window and radial domain independently. For the external spectrum, pass
``aa["v_ext"]`` and ``aa["r"]`` to ``compute_continuum_spectrum`` with the same
convergence checks. A missing or inaccurate free-reference match raises an
error; the potential and tolerances are not adjusted automatically.

The sampler bounds the energy spacing, phase increments and midpoint
curvature. Exhausting ``max_nodes`` raises an error. A resonance narrower
than the sampled intervals can still be missed; changing the unwrap
threshold cannot recover absent energy information. Metadata records the
achieved spacing, evaluated channels, matching window and fit residual.
The Numerov implementation compensates for floating-point cancellation using
summation error feedback (:cite:t:`Higham1993`, pp. 790–791) and error-free
arithmetic transforms (:cite:t:`OgitaEtAl2005`, Algorithms 3.1–3.3).
Narrow peaks still require radial refinement.

Every energy evaluates all channels from :math:`l=0` through ``l_max``.
``partial_spectrum_per_ha`` contains their finite-radius contributions with
axes ``(energy, radius, l)``; summing over the last axis gives
``spectrum_per_ha``. A prominent p resonance does not imply that the other
channels were omitted. The optional SCF ``phase-root`` scout searches
:math:`l\geq1` by default, through the accepted angular cutoff; it is separate
from this postprocessor and is not a general resonance classifier.
Phases are continuous modulo :math:`\pi`; their additive branch constant
is not a bound-state count. Sharper high-:math:`l` peaks can also require a
finer radial grid, even after energy refinement has converged.

.. _resonance-spectrum-npz:

Saving and reading the DOS
--------------------------

Set ``save_data=True`` in ``FullExternalConfig`` when calling
``solve_resonance_spectrum``. It writes ``*_dos.npz`` under ``save_output_dir/dos/``.
Paired full/external runs write directly to ``save_output_dir``.
The DOS file contains the full SCF state and its continuum
DOS integrated over the Wigner–Seitz sphere. Energy is in Ha and DOS in
states/Ha. To read the spectrum and each peak on its own energy grid:

.. code-block:: python

   with np.load(result["saved_paths"]["data_npz"], allow_pickle=False) as data:
       energy, dos = data["energy_ha"], data["dos_per_ha"]
       for i in range(int(data["resonance_count"])):
           prefix = f"resonance_{i}_"
           ell = int(data[prefix + "l"])
           peak_energy = data[prefix + "energy_ha"]
           partial_dos = data[prefix + "partial_dos_per_ha"]

Each peak includes ``fwhm_ha``, ``cumulative_electrons``, and the occupied
window integral ``electrons``. The arrays ``channel_dos_per_ha``,
``phase_shift_rad`` and ``phase_derivative_rad_per_ha`` have axes
(energy, angular momentum). A state with zero detected peaks still has a total DOS.
For a single window from ``compute_resonance_window``, call
``otter.io.save_resonance_window(path, window)``; its keys omit the peak prefix.

Definitions and units
---------------------

For energy-normalized radial waves :math:`u_{El}`, the local continuum
spectrum and its finite-radius integral are

.. math::

   g(E,r) &= \sum_l \frac{2(2l+1)}{4\pi r^2}|u_{El}(r)|^2,\\
   g_R(E) &= 4\pi\int_0^R g(E,r)r^2\,dr.

These expressions include spin and omit occupation factors
(:cite:`StarrettSaumon2014`, Eq. A3, integrated over a sphere).
``spectrum_per_ha`` stores :math:`g_R` in states/Ha, with axes
``(energy, radius)``. The radius may exceed the WS radius: continuum
electrons are not confined to the WS sphere. No energy-resolved tail is
inferred from the energy-integrated B3 density.

Bound levels are delta peaks at their retained energies, with weights

.. math::

   w_{nl}(R)=2(2l+1)\int_0^R |R_{nl}(r)|^2r^2\,dr.

``bound_weights`` has axes ``(level, radius)`` and units states; it omits
occupations (:cite:`StarrettSaumon2014`, Eq. A2). Plot these weights as labelled sticks on a second vertical axis
in the same energy panel as the continuum. A stick weight is not a DOS height.
No artificial line broadening is applied by the independent interface.

``meta["input_scf"]`` preserves recorded matching-window flags, the bound
search mode, angular channels, per-channel capacities, saturation flags and
``bound_auto_search`` history. A saturated input can still be inspected, but
its sticks represent only the retained levels. Missing search evidence is
``None`` rather than an inferred complete spectrum. These fields are copied
from the input state, including metadata-only legacy records. Resolving a
new continuum spectrum does not certify or repair the original SCF density.

For a short-range potential and a free reference, the continuum spectral
shift is

.. math::

   \Delta g(E)=\frac{2}{\pi}\sum_l(2l+1)\frac{d\delta_l}{dE}.

This is an infinite-volume excess with the appropriate spectral limit
(:cite:`Texier2002`, Sec. 2, Eq. (15), with spin degeneracy two).
Equation (18) includes a boundary term at finite radius. The spectral shift may be negative and is not :math:`g_R`.
``phase_excess_dos_per_ha`` contains its individual angular contributions.
``interval_excess_states`` gives the corresponding endpoint phase increments,
which are the exact integrals of the interpolated derivative. Endpoint
agreement alone does not establish peak resolution.

Pass ``wave_l=1`` to retain the p wave at each input seed energy.
``wave_u[i]`` is the signed, energy-normalized reduced radial wave on the
input radius grid at ``wave_energy_ha[i]``. Integrating :math:`6|u_{E1}|^2`
over radius gives the p DOS in states/Ha. ``phase_derivative_rad_per_ha[:, 1]``
gives its phase slope on the adaptive energy grid.

At finite radius, boundary terms remain. For an s wave outside a
short-range potential,

.. math::

   g_R-g_R^0 =
   \frac{2}{\pi}\frac{d\delta_0}{dE}
   -\frac{\sin(2kR+2\delta_0)-\sin(2kR)}{\pi k^2},
   \qquad E=k^2/2.

Adding a phase derivative to the free finite-volume spectrum omits this
term. The legacy ``dos_cont_scattering`` field uses the SCF phase cache;
its energy resolution and reference are unvalidated. It is retained for
compatibility, not used as a positive finite-volume DOS.

Matching and validity
---------------------

The spectrum postprocessor selects one potential-qualified window from the
radial geometry and ``match_v_tol``, independently of energy and angular
momentum. It disables the kr preference explicitly: an energy-dependent
window switch would introduce artificial phase derivatives. Exact spherical
Bessel functions remain valid in the nonoscillatory region.

SCF retains its existing kr preference and amplitude-matching windows.
Its cached phase spectrum therefore does not replace the independently
sampled postprocessor. No density normalization, radial default or SCF
convergence control is changed by requesting a spectrum.

Free and shifted bases use :math:`kr\,j_l` and :math:`kr\,y_l`. Coulomb
matching uses :math:`F_l` and :math:`-G_l`, so the same coefficient formula
returns the physical relative phase in each case
(:cite:`NISTDLMF`, Sections 33.2 and 33.11). The existing Coulomb backend
still uses a leading large-radius approximation. Its small-:math:`kr`
accuracy is not established, and its phases must not enter a free-reference
DOS calculation.

A small residual does not establish that a nonzero potential tail can be
neglected. The spectrum interface rejects a missing free-reference window
and never substitutes a free wave for a failed match.

SCF diagnostics and saved states
--------------------------------

``dos_cont_ws`` is the continuum DOS in the Wigner–Seitz sphere before B3
tail reconstruction and Fermi–Dirac weighting. On the energy grid
``dos_cont_ws_energy_ha``, the dot product of ``dos_cont_ws`` and
``dos_cont_ws_occupied_weights_ha`` gives the continuum electron count in
the sphere. The weights include both the energy quadrature and the
Fermi–Dirac occupation. This sum checks consistency with the SCF integral.
Radial and energy convergence require separate tests.

``dos_bound_ws`` uses the same finite-volume definition but preserves the
legacy Gaussian display broadening. The independent interface instead returns
unbroadened level weights. Existing per-ion and per-volume fields retain their
units; they must not be added without conversion. State-file spectral groups
retain the new WS fields and their units.

Independent postprocessing does not read legacy phase-DOS arrays. Its metadata
preserves the input SCF status without upgrading it, even when its own sampling
checks pass. Ordinary AA only reduces its existing final basis to compact
spectral arrays; it does not invoke independent energy sampling.

API
---

.. autofunction:: otter.electronic.solve_resonance_spectrum

.. autofunction:: otter.compute_electronic_spectrum

.. autofunction:: otter.electronic.spectra.compute_resonance_window

.. autofunction:: otter.electronic.spectra.continuum_dos_in_sphere

.. autofunction:: otter.electronic.spectra.spectrum_peak


.. autofunction:: otter.electronic.continuum.spectrum.compute_continuum_spectrum

Resonances in the self-consistent density
-----------------------------------------

The full quantum SCF uses adaptive Simpson integration of the real-energy
background. At each potential, Otter checks partial waves with
:math:`l\geq 1` for an inner well and an outer positive barrier in
:math:`V_{\mathrm{eff}}(r)+l(l+1)/(2r^2)`. The search for peak centers extends
from :math:`\max(E_{\min},10^{-6}\,\mathrm{Ha})` to the smaller of the
barrier height and the energy cutoff. The barrier can lie outside the
Wigner--Seitz sphere. The external SCF selects ordinary Simpson nodes using
the scattering spectrum before Fermi–Dirac weighting. It integrates each
quadratic interpolant with the occupation factor at the full-system chemical
potential.

The :doc:`iron l = 2 resonance </gen_examples/plot_iron_resonance_dos>` shows the
WS spectrum, partial-wave potentials and scattering phases. The
:doc:`carbon p resonance </benchmarks/gen_benchmarks/plot_carbon_resonance_dos>` illustrates
the electron count lost when a narrow peak is undersampled.

The search first reuses phases at existing energies. Local phase motion and
the nearby spectral weight are used to confirm candidate windows.
Overlapping windows are integrated together. Within a confirmed window the
code evaluates the scattering spectrum with four- and eight-point Gauss
rules. The relative difference of the radial vectors must be at most
``min(cont_e_tol, 2e-6)``. Only a failing subinterval is bisected. The
local depth budget is ``max(cont_e_max_depth, 18)``, with a floating-point width limit.
An unresolved estimate raises a peak-quadrature error. During a neutral
Coulomb-start calculation, a rejected main-stage window triggers one fresh
quantum SCF from a TF potential, with the same matching, occupations,
quadrature tests and stopping tolerances. The rejection and both elapsed
times are recorded in ``scf_resonance_retry``. A repeated quadrature failure
propagates. Explicit input potentials and fixed chemical potentials retain
their original paths. Set ``scf_resonance_retry_tf=False`` to inspect the
original failure. The occupation integral uses the same panels during
chemical-potential iteration.

In ``FullExternalConfig``, ``cont_resonance_search=True`` is the default.
It acts on the full adaptive Simpson solve. The coarse quantum preparation
retains its bisection mode; fixed energy grids and Thomas--Fermi solves
do not use this detector. Set ``cont_resonance_search=False`` to run the
background Simpson calculation for comparison. An explicit
``cont_adaptive_mode_stage2="phase-root"`` selects the older phase-root
scout and composite Gauss integration for the full solve. Threshold retries
preserve the selected method. Metadata records ``full_resonance_method``
and ``ext_resonance_method``. Recompute the full solution when switching
the detector before reusing that solution in a full/external calculation.

For a trapping channel with too few base-grid samples, the scout also uses
energies already evaluated by the adaptive integral on this potential.
If sampling is still insufficient, the terminal and saved diagnostics
identify the channel in ``full_resonance_undersampled_l``.

The final neutral-inner solve returns ``full_resonance_peaks`` when its WS
spectrum is available. Peak positions and full widths at half maximum (FWHM) are measured
from the partial DOS in the sphere before Fermi–Dirac weighting. Blended peaks can share a single accurate
integration window. The detection count refers to the confirmed entries;
an unresolved peak position or half-height crossing is reported explicitly.
