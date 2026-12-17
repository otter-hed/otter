.. Recorded validation output; presentation only, not solver input.

.. image:: /_static/gallery_results/plot_argha_roy_carbon_sii/figure_001.svg
   :alt: Carbon ion structure factors compared with the reference curves at five temperatures.

Numerical results
~~~~~~~~~~~~~~~~~

.. code-block:: text

     T [eV]           curve         RMSE          MAE   max|delta|   HNC residual
       20.0   current Otter   3.1913e-02   1.8809e-02   1.4563e-01     1.9257e-06
       30.0   current Otter   2.3224e-02   1.6864e-02   6.7461e-02     1.0453e-05
       40.0   current Otter   1.6283e-02   1.1262e-02   6.0628e-02     3.3425e-06
       50.0   current Otter   2.5538e-02   1.5870e-02   1.0625e-01     6.1836e-06
      100.0   current Otter   3.4659e-02   2.5783e-02   9.2808e-02     1.5580e-06

At 30 and 40 eV the HNC solutions converge, but the radial solver
classifies the shallowest bound level as marginal.
