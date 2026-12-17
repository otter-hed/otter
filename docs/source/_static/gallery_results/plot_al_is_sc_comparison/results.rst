.. Recorded validation output; presentation only, not solver input.

.. image:: /_static/gallery_results/plot_al_is_sc_comparison/figure_001.svg
   :alt: Ion structure for KS-DFT and Thomas–Fermi electrons with and without correlation feedback.

.. image:: /_static/gallery_results/plot_al_is_sc_comparison/figure_002.svg
   :alt: Aluminium bound energy levels before and after the feedback calculation.

.. image:: /_static/gallery_results/plot_al_is_sc_comparison/figure_003.svg
   :alt: Calculation time and convergence of the outer feedback iterations.

Numerical results
~~~~~~~~~~~~~~~~~

.. code-block:: text

   Al: rho=8.1 g/cc, Te=15 eV, Ti=15 eV
   SC status: experimental; Starrett--Saumon (2014), Sec. 2.4, Eqs. (19)--(20).

   model             path      mu [Ha]       Zbar       HNC residual   total wall time [s]
   ---------------------------------------------------------------------------------------
   KS-DFT            IS      0.61840617   3.162632      2.563e-05           36.88
   KS-DFT            SC      0.61840617   3.121114      1.298e-05          327.11
   Thomas--Fermi     IS      0.69292041   4.975863      5.391e-06            2.64
   Thomas--Fermi     SC      0.69292041   4.765113      8.344e-07           23.57
   SC total = initial IS calculation + SC feedback stage.

   KS-DFT finite bound levels
   level    E_IS [Ha]    E_SC [Ha]    FD_IS      FD_SC
   ---------------------------------------------------------
   1s      -54.010898  -54.153337   1.000000   1.000000
   2s       -2.813950   -3.004361   0.998028   0.998603
   2p       -1.446938   -1.633178   0.976949   0.983448
   Thomas--Fermi is a semiclassical density model and has no discrete KS-level table.
