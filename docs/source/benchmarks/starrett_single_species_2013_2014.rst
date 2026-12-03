:orphan:

Starrett--Saumon single-species ion structure
==============================================

Open circles show digitized pair distributions. The carbon state appears in
Fig. 8 of :cite:t:`StarrettSaumon2013`. Its QTCP and TFTCP curves nearly
coincide. The iron data use the reduced radius of Fig. 5 in the same paper.
The corrected upper panels appear in :cite:t:`StarrettSaumon2013Erratum`.
The hydrogen and tungsten curves shown here correspond to Fig. 2 of
:cite:t:`StarrettSaumon2014`, with radius in Bohr. Solid blue and dashed
orange lines show the Otter QM and TF calculations, respectively.

The :ref:`benchmark script <sphx_glr_benchmarks_gen_benchmarks_plot_starrett_single_species_2013_2014.py>`
calculates both electronic models at each state and plots :math:`g_{ii}(r)`.

Convergence
-----------

All twelve calculations used a 4096-point QOZ grid before padding and
satisfied the HNC residual and Fourier-transform closure tolerances.

Method
------

The IS-QM path solves the finite-temperature KS average atom; the IS-TF path
uses the Thomas--Fermi electronic model. Both feed the same pseudoatom,
finite-temperature Lindhard response, Chabrier LFC, and QOZ/HNC workflow
described by :cite:t:`StarrettSaumon2014`. Ordinary Fermi--Dirac bound
occupations are used. The benchmark also checks convergence of the full and external electronic
solutions and the treatment of levels near the continuum threshold.

Reference-data notice
---------------------

The local CSV files do not retain an open-data license or a complete
digitization history.  They are published by maintainer decision with source
attribution and license status ``NOASSERTION`` and are not covered by Otter's
BSD-3-Clause source-code license.  This repository policy does not assert a
publisher- or author-supplied data license.
