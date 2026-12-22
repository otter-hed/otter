Single-species Starrett--Saumon ion-structure benchmarks
========================================================

The pair distribution function :math:`g_{ii}(r)` is calculated for six
equilibrium states of Fe, H, C and W. Each state is calculated twice, using
Kohn–Sham and Thomas–Fermi average atoms with the same HNC closure.
Open circles show published pair distributions. Iron and carbon correspond
to Figs. 5 and 8 of :cite:t:`StarrettSaumon2013`, respectively. The quantum
and Thomas–Fermi carbon curves nearly coincide. Hydrogen and tungsten
correspond to Fig. 2 of :cite:t:`StarrettSaumon2014`.

See the :doc:`state definitions and reference-data notice
</benchmarks/starrett_single_species_2013_2014>`.

Recorded results
----------------

.. include:: /_static/gallery_results/plot_starrett_single_species_2013_2014/results.rst

Each row of ``STATE_POINTS`` supplies the element, density and both
temperatures to :class:`otter.Plasma` for the two electronic models.
