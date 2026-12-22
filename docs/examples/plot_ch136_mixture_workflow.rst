CH1.36: multicomponent electronic-to-ionic workflow
===================================================

The mixture contains 1.36 hydrogen ions per carbon ion at
:math:`\rho=5\ \mathrm{g\,cm^{-3}}` and :math:`T_e=T_i=100\,000\ \mathrm{K}`.
The species screening clouds determine the C–C, C–H and H–H pair potentials.
The QOZ/HNC equations give the corresponding partial pair distribution
functions and static structure factors.

.. math::

   \mathrm{AA}
   \rightarrow \{n_{\rm C}^{\rm scr}(k),n_{\rm H}^{\rm scr}(k)\}
   \rightarrow V_{ab}(k)
   \rightarrow \mathrm{QOZ/HNC}
   \rightarrow \{g_{ab}(r),S_{ab}(k)\}.

The full/external pseudoatom and QOZ construction follow
:cite:t:`StarrettSaumon2014`; the multicomponent equations follow
:cite:t:`StarrettEtAl2014`; and the finite-temperature jellium local-field
correction follows :cite:t:`Chabrier1990`.

Recorded results
----------------

.. include:: /_static/gallery_results/plot_ch136_mixture_workflow/results.rst

Set ``FORMULA = "CH1.36"`` in **User input**. In the result,
``ion["gij_r"][0, 1]`` is the C–H pair distribution.
