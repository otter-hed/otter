Mean ionization and chemical potential
--------------------------------------

.. image:: /_static/gallery_results/plot_carbon_ionization_levels/figure_001.svg
   :alt: Otter's two mean ionizations on the left axis and the electron chemical potential on the right, versus carbon density at 100 eV.

:math:`\bar Z=Z-Q_{\rm ion}(R_{\rm WS})` subtracts the number of ionic
electrons in the Wigner–Seitz sphere. :math:`Z^*=n_e^0/n_i` is the ratio
of the asymptotic free-electron density to the ion number density. The coral
curve shows the electron chemical potential :math:`\mu` on the right axis.

Bound levels
------------

Solid lines with circles show energies relative to the continuum edge.
Dashed lines with crosses
show the shell contributions to the ionic electron count inside the
Wigner–Seitz sphere, read on the right axes.

.. math::

   Q^{\rm ion}_{nl}(R_{\rm WS})
   = 2(2l+1) f_{\rm FD}(E_{nl}) M(E_{nl})
     \int_0^{R_{\rm WS}} f_{\rm cut}(r) |P_{nl}(r)|^2\,dr.

Here :math:`2(2l+1)` is the spin and magnetic degeneracy,
:math:`f_{\rm FD}` is the Fermi–Dirac occupation, and
:math:`P_{nl}(r)=rR_{nl}(r)` is the reduced radial wavefunction.
The pressure-ionization weight :math:`M` and radial cutoff :math:`f_{\rm cut}`
follow :cite:t:`StarrettSaumon2013`, Eqs. (79)–(81).

The sum over all bound shells gives :math:`Q_{\rm ion}(R_{\rm WS})` in
:math:`\bar Z`. Shallow energies are shown where the calculation resolved
the bound level. Only the 1s energy is shown at the marginal densities
0.45, 2.6, 4.6, 4.7 and 4.8 g/cm³.

.. image:: /_static/gallery_results/plot_carbon_ionization_levels/figure_002.svg
   :alt: The 1s core level above the outer orbital levels on a shared density axis, with shell contributions to the ionic electron count.

Continuum density of states
---------------------------

.. image:: /_static/gallery_results/plot_carbon_ionization_levels/figure_003.svg
   :alt: Continuum DOS at all 84 densities, from blue at low density to coral at high density.

The 84 spectra show continuum states per hartree within one Wigner–Seitz
sphere before Fermi weighting. Both axes use logarithmic scales. The colour
identifies density. Each curve ends at the highest energy sampled for that
density. The interactive viewer uses the common energy range of the 84 spectra.

.. raw:: html

   <p><a href="../_static/gallery_results/plot_carbon_ionization_levels/dos_viewer.html">Explore all 84 curves or compare two densities</a>.</p>
