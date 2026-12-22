Carbon structure factors: Otter PA-HNC and DFT-MD
==================================================

The carbon static ion structure factor :math:`S_{ii}(k)` is calculated at
:math:`\rho=3.51538\ \mathrm{g\,cm^{-3}}` and equilibrium temperatures of
20, 30, 40, 50 and 100 eV using pseudoatom pair potentials and the HNC
closure. The reference curves are unpublished DFT-MD results supplied by
Argha Roy (private communication).

The wavenumber is in inverse ångströms. Shading shows the reported DFT-MD
uncertainty. Its statistical definition was not supplied. See the
:doc:`reference-data notice </benchmarks/argha_roy_carbon_sii>`.

The electronic and ionic construction follows
:cite:t:`StarrettSaumon2013,StarrettSaumon2014`; the default finite-temperature
jellium local-field correction follows :cite:t:`Chabrier1990`.

Recorded results
----------------

.. include:: /_static/gallery_results/plot_argha_roy_carbon_sii/results.rst

For each temperature pair, ``plasma.solve()`` returns the carbon structure
factor in ``result["ion"]["sij_k"][0, 0]``.
