Counting electrons in the narrow carbon p resonance
====================================================

This numerical benchmark tests integration of the occupied p-channel DOS
for carbon at 1 eV and 1 g/cm³. The interval from 0.0001 to 0.0020 Ha
contains a narrow peak. A three-point Simpson rule samples the endpoints
and midpoint and misses most of the peak.

.. include:: /_static/gallery_results/plot_carbon_resonance_dos/results.rst

The energy-normalized p wave contributes a partial DOS
:math:`D_p(E)=6\int_0^{R_{\rm WS}} |u_{E1}|^2 dr`. Integrating the DOS
with the Fermi occupation counts electrons in this window, including the p
background (:cite:`StarrettSaumon2014`, Appendix A, Eqs. A3–A4).

Both quadratures use the same converged full potential. The second uses
independent Gauss–Legendre nodes in momentum with :math:`dE=k\,dk`.
The electron counts must agree within :math:`10^{-5}` electrons. The peak
position and full width at half maximum must each agree within 1% of the
width. The three-point control must miss more than one electron.
These checks test quadrature and peak resolution on this potential.
See the :doc:`iron example </gen_examples/plot_iron_resonance_dos>`
for the potential barrier, continuum DOS and scattering phase.

The partial DOS and cumulative electron count are saved in
``benchmarks/outputs/carbon_resonance_dos/resonance.npz``.

Set ``WINDOW`` in Hartree. Both integration checks use the potential
returned by ``solve_full_only``.
