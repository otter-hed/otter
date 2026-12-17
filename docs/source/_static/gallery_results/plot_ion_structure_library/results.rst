.. Recorded validation output; presentation only, not solver input.

.. image:: /_static/gallery_results/plot_ion_structure_library/figure_001.svg
   :alt: Aluminium and beryllium static ion structure factors with reference data.

.. image:: /_static/gallery_results/plot_ion_structure_library/figure_002.svg
   :alt: Pair distributions of beryllium and carbon with reference data.

Numerical results
~~~~~~~~~~~~~~~~~

.. code-block:: text

   state                                      model      obs reference                 RMSE        MAE        max
   al_gill_rho2p7_te5_ti5                     Otter KS   sii Gill KS-PAMD        1.1128e-02 8.3229e-03 3.2205e-02
   al_gill_rho2p7_te5_ti5                     Otter KS   sii Gill TF-PAMD        1.6652e-02 1.2592e-02 3.8798e-02
   al_gill_rho2p7_te5_ti5                     Otter KS   sii Gill TF-DFT-MD      4.3197e-02 3.2856e-02 8.0016e-02
   al_clerouin_rho8p1_te10_ti10               Otter KS   sii Clérouin OFMD       3.8447e-02 2.8862e-02 7.4194e-02
   al_clerouin_rho8p1_te10_ti10               Otter TF   sii Clérouin OFMD       1.0938e-02 8.1710e-03 3.0392e-02
   al_clerouin_rho8p1_te10_ti2                Otter KS   sii Clérouin OFMD       2.4677e-02 1.4627e-02 8.6082e-02
   al_clerouin_rho8p1_te10_ti2                Otter KS   sii HNC-Y-SRR           4.2243e-02 3.2434e-02 1.1722e-01
   al_clerouin_rho8p1_te10_ti2                Otter TF   sii Clérouin OFMD       1.9277e-02 1.1336e-02 8.0555e-02
   al_clerouin_rho8p1_te10_ti2                Otter TF   sii HNC-Y-SRR           3.1915e-02 2.4906e-02 7.2462e-02
   be_wunsch_rho5p544_te13_ti13               Otter-HNC  sii Wünsch DFT-MD       2.6000e-02 2.0190e-02 5.2511e-02
   be_wunsch_rho5p544_te13_ti13               Otter-HNC  sii HNC-Y-SRR           1.6638e-02 1.3548e-02 3.2525e-02
   be_wunsch_rho5p544_te13_ti13               Otter-HNC  sii HNC-KK              7.3356e-02 4.5571e-02 1.7403e-01
   be_wunsch_rho5p544_te13_ti13               Otter-HNC  sii HNC-Y               7.3990e-02 5.4721e-02 1.3678e-01
   be_wunsch_rho5p544_te13_ti13               Otter-HNC  gii Wünsch DFT-MD       6.3581e-02 4.6902e-02 1.3443e-01
   be_wunsch_rho5p544_te13_ti13               Otter-HNC  gii HNC-Y-SRR           5.1893e-02 3.4910e-02 1.2602e-01
   be_wunsch_rho5p544_te13_ti13               Otter-HNC  gii HNC-KK              4.5883e-02 3.3589e-02 8.8307e-02
   be_wunsch_rho5p544_te13_ti13               Otter-HNC  gii HNC-Y               9.4552e-02 5.9864e-02 2.0474e-01
   be_wunsch_rho5p544_te13_ti13               Otter-VMHNC sii Wünsch DFT-MD       2.4124e-02 1.9146e-02 4.6546e-02
   be_wunsch_rho5p544_te13_ti13               Otter-VMHNC sii HNC-Y-SRR           1.4502e-02 1.1928e-02 2.8624e-02
   be_wunsch_rho5p544_te13_ti13               Otter-VMHNC sii HNC-KK              7.2131e-02 4.5386e-02 1.7194e-01
   be_wunsch_rho5p544_te13_ti13               Otter-VMHNC sii HNC-Y               7.7177e-02 5.7657e-02 1.4097e-01
   be_wunsch_rho5p544_te13_ti13               Otter-VMHNC gii Wünsch DFT-MD       5.9345e-02 4.4098e-02 1.2016e-01
   be_wunsch_rho5p544_te13_ti13               Otter-VMHNC gii HNC-Y-SRR           4.5971e-02 3.1078e-02 1.1088e-01
   be_wunsch_rho5p544_te13_ti13               Otter-VMHNC gii HNC-KK              4.2394e-02 3.0797e-02 8.3619e-02
   be_wunsch_rho5p544_te13_ti13               Otter-VMHNC gii HNC-Y               1.0122e-01 6.3537e-02 2.2058e-01
   c_starrett_rho20_te50_ti50                 Otter KS   gii Starrett PA-HNC     6.6574e-03 5.1816e-03 1.6281e-02
