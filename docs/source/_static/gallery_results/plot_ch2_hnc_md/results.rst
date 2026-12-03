All nine trajectories completed 13,330 NVT steps and 133,302 NVE steps.
Each row gives the signed change in NVE total energy relative to its initial
value and the largest root-mean-square difference between HNC and MD among
C–C, C–H and H–H. The benchmark limits are
:math:`|\Delta E/E_0|\leq 0.002` and an RMSE below 0.02 for each pair.

.. list-table:: CH₂ energy conservation and pair correlations
   :header-rows: 1

   * - :math:`T_e` (eV)
     - Target :math:`T_i` (eV)
     - Mean NVE :math:`T_i` (eV)
     - :math:`\Delta E/E_0`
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

HNC took 0.482–0.809 s per state. MD and trajectory analysis took
29.34–33.65 min per state.

The radial comparison uses :math:`r\leq10` Bohr. The reciprocal-space
comparison uses :math:`k\leq4` Bohr\ :sup:`−1` and bins with at least
12 independent wavevectors. On these same intervals, the maximum pairwise
RMSE changed from 0.02004 to 0.01947 for :math:`g_{ab}` and from 0.01851
to 0.01858 for :math:`S_{ab}` relative to the 0.4.1 trajectories. The
previous page quoted 0.01283 for :math:`g_{ab}` using all 500 MD bins,
including radii beyond the displayed HNC curve.

For the repaired 29/29 eV state, the maximum pairwise RMSE is 0.00475 for
:math:`g_{ab}` and 0.01563 for :math:`S_{ab}`. The largest discrepancy
between the two MD estimates of :math:`S_{ab}` occurs at 9/1.8 eV:
the H–H RDF transform lies 0.142 below the density-mode estimate at
:math:`k=0.278` Bohr\ :sup:`−1`. The largest pairwise RMSE between
estimators is 0.01923 (previously 0.01847).

:download:`Pairwise values for both calculations (CSV) </_static/gallery_results/plot_ch2_hnc_md/nine_state_pairs.csv>`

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

Independent MD estimates
~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: /_static/gallery_results/plot_ch2_hnc_md/figure_005.svg
   :alt: RDF-transform and density-mode partial structure factors.

.. image:: /_static/gallery_results/plot_ch2_hnc_md/figure_006.svg
   :alt: RDF-transform minus density-mode partial structure factors.
