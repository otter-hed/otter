HNC convergence
~~~~~~~~~~~~~~~

All nine HNC solves with the updated radial solver met the relative
tolerance of :math:`10^{-4}`. The Newton–Krylov residual is the norm of
the change in the indirect correlation :math:`h_{ab}-c_{ab}` after one
HNC map, divided by the norm of the input. The maximum absolute mismatch
compares :math:`S_{ab}(k)` from the Ornstein–Zernike equations with the
transform of the HNC pair distributions over all species pairs and
wave numbers. Both diagnostics are dimensionless.

.. list-table:: HNC residuals for CH₂
   :header-rows: 1

   * - :math:`T_e` (eV)
     - :math:`T_i` (eV)
     - Relative HNC residual
     - Maximum absolute mismatch
   * - 9
     - 1.8
     - 1.072e-10
     - 4.379e-12
   * - 9
     - 4.5
     - 3.487e-11
     - 3.094e-13
   * - 9
     - 9
     - 2.059e-08
     - 2.713e-11
   * - 29
     - 5.8
     - 4.469e-10
     - 8.700e-12
   * - 29
     - 14.5
     - 4.271e-11
     - 3.765e-13
   * - 29
     - 29
     - 4.116e-09
     - 1.650e-11
   * - 99
     - 19.8
     - 5.381e-10
     - 8.945e-12
   * - 99
     - 49.5
     - 8.163e-11
     - 4.146e-13
   * - 99
     - 99
     - 4.363e-09
     - 6.990e-12

Recorded HNC and MD comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following table and six figures use the original HNC calculations
and MD trajectories from before the radial solver update. No new MD
trajectories were generated for the HNC calculations above.

Each row reports the change in NVE total energy from the first to the
last step, divided by the magnitude of the initial energy. Each structural
column gives the largest root-mean-square error (RMSE) among the three
species pairs. Otter compares MD with HNC at the MD sampling points
for :math:`r\leq10` Bohr and :math:`k\leq4` Bohr\ :sup:`−1`, retaining
bins with at least 12 distinct wavevector pairs. The :math:`S_{ab}`
column uses the density-mode estimate.

.. list-table:: CH₂ energy conservation and pair correlations
   :header-rows: 1

   * - :math:`T_e` (eV)
     - Target :math:`T_i` (eV)
     - Mean NVE :math:`T_i` (eV)
     - :math:`\Delta E/|E_0|`
     - :math:`g_{ab}` RMSE
     - :math:`S_{ab}` RMSE
   * - 9
     - 1.8
     - 1.777
     - -1.634e-07
     - 0.01947
     - 0.01858
   * - 9
     - 4.5
     - 4.491
     - -7.369e-07
     - 0.00867
     - 0.01074
   * - 9
     - 9
     - 8.912
     - -4.311e-08
     - 0.00729
     - 0.01458
   * - 29
     - 5.8
     - 5.874
     - -1.340e-06
     - 0.01240
     - 0.00883
   * - 29
     - 14.5
     - 14.838
     - -2.486e-06
     - 0.00463
     - 0.01496
   * - 29
     - 29
     - 28.770
     - +4.296e-06
     - 0.00475
     - 0.01563
   * - 99
     - 19.8
     - 19.350
     - +1.056e-06
     - 0.01352
     - 0.01470
   * - 99
     - 49.5
     - 49.255
     - +6.702e-06
     - 0.00605
     - 0.01304
   * - 99
     - 99
     - 99.088
     - -9.299e-05
     - 0.00577
     - 0.01125

All nine states satisfy :math:`|\Delta E|/|E_0|\leq0.002` and the
pairwise RMSE limit of 0.02. The largest errors occur at
:math:`T_e=9` eV and :math:`T_i=1.8` eV. They are 0.01947 for C–C
:math:`g_{ab}` and 0.01858 for H–H :math:`S_{ab}`.

The largest RMSE between the RDF-transform and density-mode estimates
is 0.01923 for H–H at the same state. At :math:`k=0.278` Bohr\ :sup:`−1`,
the RDF estimate lies 0.142 below the density-mode estimate.

HNC took 0.482–0.809 s per state after electronic and QOZ preparation.
MD and trajectory analysis took 29.34–33.65 min per state.

:download:`Pairwise errors for the recorded and earlier MD runs (CSV) </_static/gallery_results/plot_ch2_hnc_md/nine_state_pairs.csv>`

Pair distributions
~~~~~~~~~~~~~~~~~~

.. image:: /_static/gallery_results/plot_ch2_hnc_md/figure_001.svg
   :alt: HNC and MD partial pair distributions of CH₂.

.. image:: /_static/gallery_results/plot_ch2_hnc_md/figure_002.svg
   :alt: MD minus HNC partial pair distributions.

Static structure factors
~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: /_static/gallery_results/plot_ch2_hnc_md/figure_003.svg
   :alt: HNC and MD partial static structure factors of CH₂.

.. image:: /_static/gallery_results/plot_ch2_hnc_md/figure_004.svg
   :alt: MD minus HNC partial static structure factors.

RDF and density modes
~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: /_static/gallery_results/plot_ch2_hnc_md/figure_005.svg
   :alt: RDF-transform and density-mode partial structure factors.

.. image:: /_static/gallery_results/plot_ch2_hnc_md/figure_006.svg
   :alt: RDF-transform minus density-mode partial structure factors.
