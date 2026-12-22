Starrett et al. CH1.36 mixture pair distributions
==================================================

Figure 3 of :cite:t:`StarrettEtAl2014` gives C–C, C–H and H–H pair
distribution functions for :math:`\mathrm{CH}_{1.36}` at 2.94, 5 and
15 g/cm³ and equilibrium temperatures of 20, 50 and 100 kK. Open symbols
show the digitized ion-sphere Kohn–Sham curves. Solid lines show the Otter
calculations at the same nine states.

The orbital average atom, Appendix-A continuum, Appendix-B density tail,
pseudoatom/QOZ construction, and IS approximation follow
:cite:t:`StarrettSaumon2014`; the mixture construction follows
:cite:t:`StarrettEtAl2014`; and the finite-temperature jellium LFC follows
:cite:t:`Chabrier1990`.  See :doc:`the provenance, numerical metrics, model
configuration, and redistribution boundary
</benchmarks/starrett_et_al_2014_mixtures_fig3>` for interpretation.
The comparison figure is exported as matching PNG and vector PDF files under
``benchmarks/outputs/starrett_et_al_2014_mixtures_fig3/figures``.

Recorded results
----------------

.. include:: /_static/gallery_results/plot_starrett_et_al_2014_mixtures_fig3/results.rst

The script uses ``formula="CH1.36"`` and converts ``TE_VALUES_KK`` and
``TI_VALUES_KK`` to eV before calling :meth:`otter.Plasma.solve`.
