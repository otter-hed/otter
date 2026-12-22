Experimental IS/SC feedback for aluminium
=========================================

This example compares the ion-sphere (IS) construction with Otter's
**experimental** self-consistent (SC) average-atom/QOZ feedback for aluminium
at :math:`\rho=8.1\ {\rm g\,cm^{-3}}` and
:math:`T_e=T_i=15\ {\rm eV}`.  Both orbital Kohn--Sham DFT (KS-DFT) and
finite-temperature Thomas--Fermi (TF) electrons are shown.

The SC iteration follows :cite:t:`StarrettSaumon2014`, Sec. 2.4,
Eqs. (19)–(20). The ion distribution and the ion–electron correlation
potential enter the next electronic iteration. The chemical potential is
held at its converged IS value.
For the quantum model, weakly bound states are matched to a zero-potential
exterior. The final SC iterations refine the electronic solution and test
the residual in the correlation potential before mixing.

Recorded results
----------------

In the ion-structure panels, solid curves show the IS result and dashed curves
show the SC extension. The SC runtime includes the initial IS calculation.

.. include:: /_static/gallery_results/plot_al_is_sc_comparison/results.rst

The script passes the result of ``plasma.solve()`` to
:func:`otter.experimental.solve_sc_feedback` for each electronic model.
