.. Recorded validation output; presentation only, not solver input.

.. image:: /_static/gallery_results/plot_carbon_lfc_sensitivity/figure_001.svg
   :alt: Carbon radial electron densities shared by all five local-field models.

.. image:: /_static/gallery_results/plot_carbon_lfc_sensitivity/figure_002.svg
   :alt: Local-field corrections, electron responses and effective ion potentials for carbon.

.. figure:: /_static/gallery_results/plot_carbon_lfc_sensitivity/figure_003.svg
   :alt: Electron response and local-field contribution to the pair potential at small wavenumber.

   At small :math:`k` the electron responses nearly coincide, yet the pair
   potentials separate. Their local-field contribution is
   :math:`4\pi G(k)q(k)^2/k^2`. The models have different limits for
   :math:`G(k)/k^2` while the screening cloud is held fixed.
   See :doc:`/user_guide/carbon_lfc_sensitivity` for the derivation.

.. image:: /_static/gallery_results/plot_carbon_lfc_sensitivity/figure_004.svg
   :alt: Pair distribution functions and ion structure factors at 2 and 100 eV.

Numerical results
~~~~~~~~~~~~~~~~~

.. code-block:: text

     T[eV]              model     max|dg|     max|dS|   max|dV|[Ha Bohr^3]
       2.0               none     0.40075     0.15405             19.55498
       2.0            hubbard     0.06136     0.06091             17.72926
       2.0     utsumiichimaru     0.00118     0.00054              0.08059
       2.0       chabrier1990     0.00000     0.00000              0.00000
       2.0        gregori2007     0.00196     0.00186              0.36032
     100.0               none     0.00431     0.00542             24.62355
     100.0            hubbard     0.00146     0.00407             19.15080
     100.0     utsumiichimaru     0.00025     0.00033              1.56514
     100.0       chabrier1990     0.00000     0.00000              0.00000
     100.0        gregori2007     0.00044     0.00032              1.34063

   Low-k audit at T=2 eV, k=0.05633257 Bohr^-1
                model         chi_ee    dchi/chi_ref[%]      G/k^2[Bohr^2]        V_LFC         V_ii
                 none -2.5214329e-04     -3.0909701e-02      0.0000000e+00      0.00000     94.84024
              hubbard -2.5229197e-04      2.8040400e-02      1.8599682e-01     37.28424    132.12448
       utsumiichimaru -2.5222157e-04      1.2742164e-04      9.7954327e-02     19.63556    114.47580
         chabrier1990 -2.5222125e-04      0.0000000e+00      9.7552303e-02     19.55498    114.39522
          gregori2007 -2.5222269e-04      5.6972067e-04      9.9349800e-02     19.91530    114.75554
