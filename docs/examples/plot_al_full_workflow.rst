Al: complete electronic-to-ionic workflow
=========================================

For aluminium at :math:`\rho=8.1\ \mathrm{g\,cm^{-3}}` and
:math:`T_e=T_i=1\ \mathrm{eV}`, the average-atom electron densities determine
the effective ion pair potential. Solving the ion correlation equations gives
the pair distribution function and static structure factor.

.. math::

   \mathrm{KS\!-\!DFT\ AA}
   \rightarrow \{n_{\rm ion},n_{\rm scr}\}
   \rightarrow V_{ii}
   \rightarrow \mathrm{OZ/HNC}
   \rightarrow \{g_{ii},S_{ii}\}.

The full/external pseudoatom partition, continuum density, asymptotic density
tail, and QOZ construction follow :cite:t:`StarrettSaumon2014`. The default
finite-temperature jellium local-field correction follows
:cite:t:`Chabrier1990`.

The first figure shows unweighted bound-state wavefunctions, the electron density
assigned to each orbital, and its form factor. The following figures show the electronic
structure, density of states (DOS), pair interactions, and ionic correlations.
Vertical lines locate the discrete levels on a logarithmic binding-energy axis.
At the continuum threshold the energy scale changes to linear. The curve gives the continuum DOS inside the Wigner–Seitz sphere, before
Fermi–Dirac weighting.
See :doc:`/experimental/continuum_spectra`.
The potential panels compare :math:`V_{ii}` and :math:`V_{ei}` on symmetric
logarithmic axes, retaining both signs without rescaling the data.
The Rayleigh weight per ion is
:math:`W_R(k)=|f(k)+q(k)|^2 S_{ii}(k)`.

Results
-------

.. include:: /_static/gallery_results/plot_al_full_workflow/results.rst
