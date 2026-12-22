Carbon: local-field-correction sensitivity
==========================================

Carbon is calculated at :math:`\rho=5\ \mathrm{g\,cm^{-3}}` for two equilibrium
temperatures, 2 and 100 eV. At each temperature, the same Kohn–Sham average
atom and screening cloud are used for all five models. Varying the static
electron local-field correction (LFC) changes the electron response, the
effective ion–ion potential and the resulting ion correlations.

The pseudoatom/QOZ construction follows :cite:t:`StarrettSaumon2014`.  The
models are RPA, Hubbard :cite:p:`Hubbard1958`, Utsumi--Ichimaru
:cite:p:`UtsumiIchimaru1982`, Chabrier-1990 :cite:p:`Chabrier1990`, and the
Gregori interpolation :cite:p:`GeldartVosko1966,GregoriEtAl2007`.  Otter's
Gregori/Geldart--Vosko implementation is an attributed NumPy port from
JaXRTS :cite:p:`LutgertEtAl2026`; the exact revision and BSD-3-Clause notice
are recorded in ``THIRD_PARTY_NOTICES.md``.

Further numerical definitions and interpretation are given in
:doc:`the LFC model-study notes </user_guide/carbon_lfc_sensitivity>`.

Recorded results
----------------

.. include:: /_static/gallery_results/plot_carbon_lfc_sensitivity/results.rst

The script passes ``result["electronic"]`` to
:meth:`otter.Plasma.solve_from_electronic` for each LFC model.
