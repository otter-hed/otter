Starrett--Saumon electronic levels and ionization
==================================================

This benchmark compares Otter ion-sphere (IS) and experimental
self-consistent (SC) diagnostics with Tables I--III of
:cite:t:`StarrettSaumon2013` (doi:
`10.1103/PhysRevE.87.013104
<https://doi.org/10.1103/PhysRevE.87.013104>`__). It covers bound energies,
pressure-ionization weights and mean ionization.

The published tables give solutions of the coupled average-atom and
two-component-plasma equations (QTCP or TFTCP). Appendix B describes the
ion-sphere solution as the initial guess. For aluminium at 15 eV, Table I
gives the 3s level energy as :math:`-0.0125` Ha (about :math:`-0.340` eV).

For a bound level of energy :math:`E<0`, Otter uses Eq. (81) on p. 013104-7,

.. math::

   M(E)=\operatorname{erf}\!\left[-2\sqrt{\ln 2}\,E/\gamma\right],

where :math:`\gamma` is the level-broadening parameter. Otter obtains it
from the Drude relaxation time using the Ziman conductivity and the
transport cross section calculated from the scattering phase shifts.
The tables give Otter values to three significant digits and published
values at the article's precision. Every :math:`E` and :math:`\gamma`
entry uses Hartree, while
:math:`M(E)` and both ionization definitions are dimensionless.

Otter-IS denotes the ion-sphere calculation. Otter-SC includes ion-structure
feedback based on Sec. 2.4 of
:cite:t:`StarrettSaumon2014`: it feeds QOZ/HNC ion structure back into the
average atom while holding the converged IS chemical potential fixed.
This fixed-chemical-potential iteration differs from the simultaneous 2013
QTCP/TFTCP solver. Al uses quantum orbitals;
Fe uses Thomas--Fermi electrons, matching the model named for Table III.

QM SC feedback uses zero-tail shallow-state matching by default,
adaptive full-AA precision and the unmixed correlation-potential residual.
The output reports the residual of the outer iteration separately from the
electronic SCF convergence and records any refinement of the electronic solution.

Recorded results
----------------

.. include:: /_static/gallery_results/plot_starrett_saumon_2013_electronic/results.rst

For each state, :func:`otter.experimental.solve_sc_feedback` starts
from the ion-sphere result returned by ``plasma.solve()``.
