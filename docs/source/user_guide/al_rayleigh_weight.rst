Aluminium static Rayleigh weight
================================

The :doc:`aluminium example </gen_examples/plot_al_rayleigh_weight>` calculates
the elastic Rayleigh weight per ion at :math:`T_e=T_i=10\,\mathrm{eV}` and
:math:`\rho=2.7,\ 8.1,\ 15\ \mathrm{g\,cm^{-3}}`. For each density, the
ion-structure NPZ contains the screening cloud :math:`q(k)`, ionic form
factor :math:`f(k)` and ion structure factor :math:`S_{ii}(k)` on the same
wavenumber grid. :func:`otter.rayleigh_weight` combines them as

.. math::

   W_R(k)=|f(k)+q(k)|^2 S_{ii}(k).

This is the single-species limit of :cite:t:`ChapmanEtAl2015`, Eq. (2).
Run the density scan from the repository root::

   poetry run python examples/runners/plot_al_rayleigh_weight.py
