.. Recorded validation output; presentation only, not solver input.

.. image:: /_static/gallery_results/plot_ion_structure_library/figure_001.svg
   :alt: Aluminium and beryllium static ion structure factors with reference data.

.. image:: /_static/gallery_results/plot_ion_structure_library/figure_002.svg
   :alt: Pair distributions of beryllium and carbon with reference data.

Numerical results
~~~~~~~~~~~~~~~~~

.. code-block:: text

   state                                      model      obs reference                 RMSE        MAE        max
   al_gill_rho2p7_te5_ti5                     Otter KS   sii Gill KS-PAMD        1.1147e-02 8.3394e-03 3.2241e-02
   al_gill_rho2p7_te5_ti5                     Otter KS   sii Gill TF-PAMD        1.6657e-02 1.2596e-02 3.8828e-02
   al_gill_rho2p7_te5_ti5                     Otter KS   sii Gill TF-DFT-MD      4.3173e-02 3.2838e-02 7.9956e-02
   al_clerouin_rho8p1_te10_ti10               Otter KS   sii Clérouin OFMD       3.8447e-02 2.8862e-02 7.4195e-02
   al_clerouin_rho8p1_te10_ti10               Otter TF   sii Clérouin OFMD       1.0938e-02 8.1710e-03 3.0392e-02
   al_clerouin_rho8p1_te10_ti2                Otter KS   sii Clérouin OFMD       2.4673e-02 1.4629e-02 8.6048e-02
   al_clerouin_rho8p1_te10_ti2                Otter KS   sii HNC-Y-SRR           4.2265e-02 3.2455e-02 1.1724e-01
   al_clerouin_rho8p1_te10_ti2                Otter TF   sii Clérouin OFMD       1.9277e-02 1.1336e-02 8.0555e-02
   al_clerouin_rho8p1_te10_ti2                Otter TF   sii HNC-Y-SRR           3.1915e-02 2.4906e-02 7.2462e-02
   be_wunsch_rho5p544_te13_ti13               Otter-HNC  sii Wünsch DFT-MD       2.6001e-02 2.0192e-02 5.2515e-02
   be_wunsch_rho5p544_te13_ti13               Otter-HNC  sii HNC-Y-SRR           1.6634e-02 1.3539e-02 3.2527e-02
   be_wunsch_rho5p544_te13_ti13               Otter-HNC  sii HNC-KK              7.3300e-02 4.5546e-02 1.7372e-01
   be_wunsch_rho5p544_te13_ti13               Otter-HNC  sii HNC-Y               7.4009e-02 5.4735e-02 1.3678e-01
   be_wunsch_rho5p544_te13_ti13               Otter-HNC  gii Wünsch DFT-MD       6.3582e-02 4.6904e-02 1.3443e-01
   be_wunsch_rho5p544_te13_ti13               Otter-HNC  gii HNC-Y-SRR           5.1892e-02 3.4911e-02 1.2601e-01
   be_wunsch_rho5p544_te13_ti13               Otter-HNC  gii HNC-KK              4.5877e-02 3.3586e-02 8.8297e-02
   be_wunsch_rho5p544_te13_ti13               Otter-HNC  gii HNC-Y               9.4556e-02 5.9866e-02 2.0475e-01
   be_wunsch_rho5p544_te13_ti13               Otter-VMHNC sii Wünsch DFT-MD       2.4126e-02 1.9148e-02 4.6549e-02
   be_wunsch_rho5p544_te13_ti13               Otter-VMHNC sii HNC-Y-SRR           1.4498e-02 1.1922e-02 2.8626e-02
   be_wunsch_rho5p544_te13_ti13               Otter-VMHNC sii HNC-KK              7.2075e-02 4.5361e-02 1.7164e-01
   be_wunsch_rho5p544_te13_ti13               Otter-VMHNC sii HNC-Y               7.7196e-02 5.7670e-02 1.4096e-01
   be_wunsch_rho5p544_te13_ti13               Otter-VMHNC gii Wünsch DFT-MD       5.9346e-02 4.4100e-02 1.2015e-01
   be_wunsch_rho5p544_te13_ti13               Otter-VMHNC gii HNC-Y-SRR           4.5971e-02 3.1079e-02 1.1087e-01
   be_wunsch_rho5p544_te13_ti13               Otter-VMHNC gii HNC-KK              4.2388e-02 3.0793e-02 8.3608e-02
   be_wunsch_rho5p544_te13_ti13               Otter-VMHNC gii HNC-Y               1.0123e-01 6.3540e-02 2.2059e-01
   be_wunsch_rho5p544_te13_ti13               Otter-MD   sii Wünsch DFT-MD       2.6313e-02 2.0924e-02 4.8405e-02
   be_wunsch_rho5p544_te13_ti13               Otter-MD   sii HNC-Y-SRR           1.5119e-02 1.2679e-02 3.0992e-02
   be_wunsch_rho5p544_te13_ti13               Otter-MD   sii HNC-KK              5.6188e-02 3.5164e-02 1.5141e-01
   be_wunsch_rho5p544_te13_ti13               Otter-MD   sii HNC-Y               7.8817e-02 5.7852e-02 1.5011e-01
   be_wunsch_rho5p544_te13_ti13               Otter-MD   gii Wünsch DFT-MD       6.0968e-02 4.4868e-02 1.1995e-01
   be_wunsch_rho5p544_te13_ti13               Otter-MD   gii HNC-Y-SRR           4.6431e-02 3.1815e-02 1.0817e-01
   be_wunsch_rho5p544_te13_ti13               Otter-MD   gii HNC-KK              3.8051e-02 2.8202e-02 7.4430e-02
   be_wunsch_rho5p544_te13_ti13               Otter-MD   gii HNC-Y               1.0463e-01 6.6776e-02 2.2679e-01
   c_starrett_rho20_te50_ti50                 Otter KS   gii Starrett PA-HNC     6.6633e-03 5.1869e-03 1.6273e-02
