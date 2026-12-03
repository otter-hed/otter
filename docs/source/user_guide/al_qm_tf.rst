Aluminium KS-DFT versus Thomas--Fermi
=====================================

Kohn–Sham density-functional theory (KS-DFT) and finite-temperature
Thomas–Fermi (TF) theory give two estimates of the electronic structure of
aluminium. Both calculations use the same ion-sphere model, Chabrier
local-field correction and HNC closure. The density is fixed while the
temperature varies:

.. math::

   \rho=8.1\ \mathrm{g\,cm^{-3}},\qquad
   T_e=T_i\in\{1,15,50,100\}\ \mathrm{eV}.

The TF construction follows Eqs. (2)--(11) of
:cite:t:`StarrettSaumon2014`, while the finite-temperature jellium
local-field correction follows :cite:t:`Chabrier1990`.  These citations
define the methods; no numerical curve is extracted from either paper.

Run the comparison
------------------

:ref:`sphx_glr_gen_examples_plot_al_qm_tf.py`

Calculate both models at each temperature::

    poetry run python examples/runners/plot_al_qm_tf.py

Results are written under ``benchmarks/outputs/al_qm_tf/gallery_recomputed``.

What is plotted
---------------

The electronic figure compares:

* :math:`4\pi r^2[n_{\rm full}(r)-n_0]` for KS-DFT and TF, shown over
  :math:`-1\leq r\leq8` Bohr; and
* :math:`4\pi r^2n_{\rm scr}(r)` for both models, shown over
  :math:`-1\leq r\leq12` Bohr.

The negative lower limits are visual margins only; the radial grids begin at
positive :math:`r`. The ionic-density partition is available in the NPZ
export. Separate panels show the resulting
:math:`g_{ii}(r)` and :math:`S_{ii}(k)`.

Temperature sequence
--------------------

At 1 and 15 eV the TF partition gives about 1.8 more ionized electrons per
atom than KS-DFT. At 100 eV the difference changes sign and its magnitude
falls to about 0.2 electrons per atom. The root-mean-square differences in
both ionic observables decrease across the four temperatures.

The table gives :math:`\Delta Z=\bar Z_{\rm TF}-\bar Z_{\rm KS}` for the
pseudoatom partition in the September 2026 calculation. The root-mean-square
differences cover :math:`r\leq 12` Bohr for :math:`g_{ii}(r)` and
:math:`k\leq 6` Bohr\ :sup:`-1` for :math:`S_{ii}(k)`.

.. list-table::
   :header-rows: 1
   :widths: 12 15 15 15

   * - :math:`T` [eV]
     - :math:`\Delta Z`
     - RMSE :math:`g_{ii}`
     - RMSE :math:`S_{ii}`
   * - 1
     - +1.84369
     - 0.06051
     - 0.07196
   * - 15
     - +1.81326
     - 0.04190
     - 0.03437
   * - 50
     - +0.66385
     - 0.01167
     - 0.01078
   * - 100
     - -0.19889
     - 0.00280
     - 0.00249

Numerical record
----------------

The four pickle-free NPZ files record converged full/external AA stages,
threshold-state status, HNC residuals below :math:`10^{-6}`, transform-closure
mismatches below :math:`10^{-3}`, and the model settings and checksums needed
to reproduce the figures.  The archive retains radii up to 20 Bohr and wavenumbers up to
20 Bohr\ :sup:`-1`. The quantities have the following units:

* density: Bohr\ :sup:`-3`
* radius: Bohr
* wavenumber: Bohr\ :sup:`-1`
* chemical and real-space potential energy: Hartree
* reciprocal-space pair potential: Hartree Bohr\ :sup:`3`
* :math:`g_{ii}` and :math:`S_{ii}`: dimensionless

The API model labels are ``("qm", "tf")``; figures identify ``qm`` as
KS-DFT.
