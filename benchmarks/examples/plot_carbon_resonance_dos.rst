Counting electrons in the narrow carbon p resonance
====================================================

For carbon at 1 eV and 1 g/cm³, the occupied p-channel DOS integrated from
0.0001 to 0.0020 Ha gives 1.864 electrons inside the Wigner–Seitz sphere.
A single Simpson interval using the two endpoints and the midpoint gives
0.315 electrons.

.. include:: /_static/gallery_results/plot_carbon_resonance_dos/results.rst

The energy-normalized p wave contributes a partial DOS
:math:`D_p(E)=6\int_0^{R_{\rm WS}} |u_{E1}|^2 dr`. Integrating the DOS
with the Fermi occupation counts electrons in this window, including the p
background (:cite:`StarrettSaumon2014`, Appendix A, Eqs. A3–A4).
The energy and momentum integrals use the same converged full potential and
independent sample points. See the :doc:`iron example </gen_examples/plot_iron_resonance_dos>`
for the potential barrier, continuum DOS and scattering phase.

The partial DOS and cumulative electron count are saved in
``benchmarks/outputs/carbon_resonance_dos/resonance.npz``.
