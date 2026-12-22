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

The first panel shows :math:`4\pi r^2 R_{n\ell}(r)` without occupation
weights. For display, the largest lobe in absolute value is positive.
The stored orbitals retain the solver's sign. The orbital densities depend
on :math:`|R_{n\ell}|^2` (:cite:t:`StarrettSaumon2014`, p. 40, Eq. A2).
The other panels show the ionic density and form factor of each orbital.

The remaining figures show the electronic structure, density of states
(DOS), pair interactions and ionic correlations.
Vertical lines locate the discrete levels on a logarithmic binding-energy axis.
The continuum uses a linear energy axis and shows the DOS inside the
Wigner–Seitz sphere before Fermi–Dirac weighting.
See :doc:`/experimental/continuum_spectra`.
The potential panels compare :math:`V_{ii}` and :math:`V_{ei}` on symmetric
logarithmic axes, retaining both signs without rescaling the data.
The Rayleigh weight per ion is
:math:`W_R(k)=|f(k)+q(k)|^2 S_{ii}(k)`.

Results
-------

.. include:: /_static/gallery_results/plot_al_full_workflow/results.rst

The script sets ``formula="Al"`` and calls :meth:`otter.Plasma.solve` once.
All five figures use the same result.
