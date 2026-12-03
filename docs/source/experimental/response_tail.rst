Response-assisted density tail
==============================

Quantum full/external calculations use a five-column density continuation
with local linear response. Full starts from a TF potential and external
starts from zero. The default radial grid uses
4096 radial points and the existing continuum-energy rule. The quantum
radius is :math:`7R_g`, the handoff is :math:`5.5R_g`, and the maximum fit
radius is :math:`6.5R_g`, where :math:`R_g` is the numerical geometry scale.
The local fit width is :math:`0.6R_{WS}`, bounded by the quantum prefix.

Density approximation
---------------------

.. math::

   n(r)-n_0 &= p(r) + A\frac{e^{-k_{\rm TF}r}}{r}\\
   &\quad+\frac{e^{-2br}}{r^2}\bigl[C\sin(2ar)+D\cos(2ar)\bigr]\\
   &\quad+\frac{e^{-2br}}{r^3}\bigl[E\sin(2ar)+F\cos(2ar)\bigr],\\
   p(r) &= -n_0'(\mu,T)V_{\rm eff}(r).

The screened term and :math:`k_{\rm TF}` follow Appendix B of
:cite:t:`StarrettSaumon2014`. Its printed Eq. (B3) omits the exponential
decay and interchanges the labels of the oscillation and damping parameters.
Otter uses :math:`e^{-2br}\sin(2ar+\delta)/r^3` with :math:`a,b` from
:cite:t:`PironBlenski2011`, Eqs. (39)--(41). Otter adds the inverse-square
sine and cosine to fit the density at finite radius. The prescribed response
:math:`p(r)` is the first-order expansion of the local Fermi density
:math:`n_0(\mu-V_{\rm eff},T)` in Eqs. (2) and (6) of
:cite:t:`StarrettSaumon2014`. It applies to weak, slowly varying potentials
and introduces no fitted coefficient.
Since the input potential includes XC, no additional exchange-screening
denominator is applied to this local coefficient.

``match_response_tail`` fits the five coefficients by column-scaled least
squares. Density and slope rows use the same centered difference. All fit
and blend samples lie inside the supplied quantum prefix; outer density
values never enter the fit. The quantum density before the cut is preserved.
No charge normalization, density clipping or automatic radius increase is
applied. The low-level function accepts an explicitly supplied ``p(r)``.

.. autofunction:: otter.electronic.continuum.response_tail.match_response_tail

Initialization and iteration
----------------------------

Set ``FullExternalConfig.b3_tail_model`` to choose the density fit for both
the full and the external SCF:

* ``"five_column"`` uses the five fitted terms above and the prescribed
  response :math:`p(r)`. The input default is ``"five_column"``, recorded as ``"response_linear"``.
* ``"three_column"`` (also accepted as ``"starrett"``) fits the screened term and the two
  inverse-cubic oscillatory terms, with :math:`p(r)=0`.

Both choices use the configured fitting window and mixing scheme. Set
``ext_b3_tail_model`` to override the choice for the separate external SCF.
Coarse preparation uses its own ``b3_tail_stage1_model="full"`` by default.
Setting this to ``None`` uses the main choice during preparation as well.

For both named choices, ``scf_tail_response=True`` preconditions the
potential-mixing residual when B3 is evaluated inside SCF. Given the residual
:math:`F=V_{out}-V_{in}`, it solves

.. math::

   s + H[\chi s] = F,\qquad
   \chi(r)=n_0'(\mu,T)\Theta(r-R_{cut}).

Here :math:`H` is the existing finite-box trapezoidal Hartree operator.
Setting :math:`y=rH[\chi s]` gives a symmetric tridiagonal system. Its boundary
rows preserve the native zero interior charge at the first sample and zero
exterior density at the last. This discrete elimination requires no screening
pole or additional density outside the box.

The mixer receives :math:`V_{in}+s`; diagnostics retain the physical
:math:`V_{out}`. The inverse preserves the zero of the physical residual.
XC and fit-coefficient derivatives are omitted from this approximate Jacobian,
while remaining in the physical map. This is a numerical preconditioner,
not a new density model. Full-stage scalar damping is 0.3; the existing
external damping is unchanged.

SCF stops only after dn and dv are below their configured defaults of
:math:`10^{-6}` for three consecutive iterations. PA/source charge, matching
and physical-map residuals remain separate diagnostics.

Controls and limitations
------------------------

Explicit ``b3_tail_model`` controls remain available:

* ``full`` retains the legacy three-column B3 with unpreconditioned mixing.
* ``five`` omits the prescribed response from the five-column form.
* ``response_five`` adds :math:`n_0''(\mu,T)V_{\rm eff}^2/2` to the linear term.
* ``response_pole`` uses the experimental imaginary-axis screening-pole
  approximation and requires Dirac exchange. An absent or unresolved pole
  raises an error; no local substitution is made.

A zero background is a regular supported limit. Negative continuations
remain errors. Neither a successful fit nor successful SCF stopping proves
that the tail or the continuum spectrum is accurate.

At fixed orbital inputs, the local-linear candidate improves 23 of 24
archived full/external branch comparisons; the remaining difference is about
:math:`5.1\times10^{-10}n_0`. These are density-approximation controls, not proof
of exact PA neutrality. The native Coulomb-start matrix covers H, C and Fe at
1, 20 and 100 eV and 1, 10 and 50 g/cm³. It completes 25/27 states; C at
1 eV, 1 g/cm³ and Fe at 100 eV, 1 g/cm³ retain the baseline time limits.
No new failure appears in that matrix. Across the 24 complete baseline pairs,
the median time ratio is 0.80, with individual ratios from 0.52 to 1.71.

Finite-box PA diagnostics worsen in five pairs and remain sensitive to
continuation under the same dn/dv tolerances. They are reported independently;
this integration does not certify infinite-radius charge closure, generic
resonance completeness or all XC models. Coulomb initialization, regular-origin
starts and phase-root integration remain explicit options.
