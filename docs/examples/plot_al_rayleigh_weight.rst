Al: elastic Rayleigh weight versus density
==========================================

The curves show the elastic Rayleigh weight of aluminium at mass densities of
2.7, 8.1 and 15 g/cm³. The electron and ion temperatures are fixed at 10 eV.
For a single ion species, the weight per ion follows from Eq. (2) of
:cite:t:`ChapmanEtAl2015`:

.. math::

   W_R(k)=\left|f(k)+q(k)\right|^2 S_{ii}(k).

The ionic form factor :math:`f(k)` and the screening cloud :math:`q(k)` add
as scattering amplitudes. The static ion structure factor :math:`S_{ii}(k)`
accounts for correlations between ions. Otter obtains :math:`f(k)` from the
electron density assigned to the ion (:cite:`StarrettSaumon2014`).

Recorded results
----------------

.. include:: /_static/gallery_results/plot_al_rayleigh_weight/results.rst

Edit ``RHO_VALUES_G_CC`` to change the density scan. Each call to
``plasma.solve()`` saves an ``ion_structure`` state.
