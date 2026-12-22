Bethkenhagen et al. carbon-ionization comparison
================================================

This benchmark compares Otter's carbon ionization diagnostics at
:math:`T_e=100` eV with the model-dependent :math:`Z^{\rm free}` curves in
Figure 3 of :cite:t:`BethkenhagenEtAl2020`.

Otter reports :math:`\bar Z=Z-Q_{\rm ion}(R_{\rm WS})` and
:math:`Z^*=n_e^0/n_i`.  The published curves use several different electron
partitions, so no pointwise error metric is assigned.

Recorded results
----------------

.. include:: /_static/gallery_results/plot_bethkenhagen_et_al_2020_carbon_ionization/results.rst

The script uses ``solve_full_only`` on the same density grid as the
:doc:`carbon example </gen_examples/plot_carbon_ionization_levels>`.
