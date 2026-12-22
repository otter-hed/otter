Beryllium ionization: Döppner et al. (2023)
===========================================

Beryllium ionization at :math:`T_e=50,100,150` eV and mass densities from
1 to 70 g/cm³ is compared with Fig. 3(a) of
:cite:t:`DoppnerEtAl2023`. Otter uses the QM ion-sphere model with Dirac
exchange. The Wigner–Seitz ionization and background ionization are

.. math::

   \overline{Z}=4-4\pi\int_0^{R_{\rm WS}}n_{\rm ion}(r)r^2dr,
   \qquad Z^*=n_e^0/n_i.

The density assigned to the ion includes the pressure-ionization weight
and radial cutoff of :cite:t:`StarrettSaumon2013` (p. 013104-7, Eqs. 79–81).
Ionization definitions depend on the electron partition used by each model.
The Stewart--Pyatt and OPAL reference curves in the 150 eV panel are at
160 eV, as labelled in the paper.

Recorded results
----------------

.. include:: /_static/gallery_results/plot_doppner_2023_be_ionization/results.rst

The script calls ``solve_full_only`` for every combination of
``TE_VALUES_EV`` and ``RHO_VALUES_G_CC``.
