Aluminium KS-DFT and Thomas--Fermi comparison
==============================================

The calculations compare Kohn–Sham density-functional theory (KS-DFT) and
finite-temperature Thomas–Fermi (TF) theory for aluminium at
:math:`\rho=8.1\ \mathrm{g\,cm^{-3}}` and :math:`T_e=T_i=1,\ 15,\ 50,\ 100\ \mathrm{eV}`.
Both models use the same ion-sphere approximation, Chabrier local-field
correction and HNC closure.

The model follows :cite:t:`StarrettSaumon2014` and the finite-temperature
jellium LFC follows :cite:t:`Chabrier1990`.  See :doc:`the model-comparison
notes </user_guide/al_qm_tf>` for convergence criteria, units, and
interpretation.

Recorded results
----------------

.. include:: /_static/gallery_results/plot_al_qm_tf/results.rst

For each temperature pair, the script calls :meth:`otter.Plasma.solve`
with ``electronic_model="qm"`` and ``electronic_model="tf"``.
