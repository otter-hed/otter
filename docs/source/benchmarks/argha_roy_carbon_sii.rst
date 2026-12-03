:orphan:

Carbon PA-HNC and DFT-MD comparison
===================================

This benchmark compares Otter carbon static ion structure factors with
unpublished DFT-MD data provided by Dr. Argha Roy (private communication) at

.. math::

   \rho=3.51538\ {\rm g\,cm^{-3}},\qquad
   T_e=T_i=20,30,40,50,100\ {\rm eV}.

Otter uses the average-atom and pseudoatom/QOZ method of
:cite:t:`StarrettSaumon2013,StarrettSaumon2014` with the static jellium LFC of
:cite:t:`Chabrier1990`.  Each displayed Otter result passes full/external AA,
threshold-state, HNC fixed-point, and transform-closure checks.

The Otter wavenumbers are converted to inverse ångströms for comparison with
the DFT-MD data. Shading shows the uncertainty in the third reference column.
Its statistical definition was not supplied.

Reproduce the comparison
------------------------

Run the downloadable source from :doc:`gen_benchmarks/plot_argha_roy_carbon_sii`::

    python plot_argha_roy_carbon_sii.py

The script saves the calculated structure factors and figures under
``benchmarks/outputs/argha_roy_carbon_sii/``.

Reference-data notice
---------------------

Argha Roy supplied the unpublished DFT-MD data.  No open-data license is recorded, so the repository assigns
license status ``NOASSERTION`` and does not cover these values under Otter's
BSD software license.  Per-file checksums and attribution are stored in
``src/otter/data/reference_data/argha_roy_carbon_sii/manifest.json``.
