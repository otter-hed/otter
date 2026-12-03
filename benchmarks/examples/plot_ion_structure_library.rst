Ion-structure literature library
================================

.. note::

   The electronic and ionic states have been recalculated with default AA
   controls. Be MD uses the same IS-QOZ potential as HNC and VMHNC.
   See :doc:`/benchmarks/validation_0_4_1`.

This benchmark compares Otter ion-structure results with literature curves for
aluminium, beryllium, and carbon.

In the four-panel :math:`S_{ii}(k)` figure, panel 1 uses Gill *et al.*,
Fig. 3 :cite:p:`GillEtAl2015`; panels 2 and 3 use Clérouin *et al.*, Fig. 1
:cite:p:`ClerouinEtAl2015`; and panel 4 uses Wünsch *et al.*, Fig. 2
:cite:p:`WunschEtAl2009`.  For Wünsch Be, ordinary HNC, Rosenfeld--Ashcroft
VMHNC and LAMMPS MD reuse one IS-QOZ pair potential. For MD, each shaded band extends two standard errors above and below
the mean. The estimates use time blocks for the radial distribution function
and per-frame averages over reciprocal-space shells for the structure factor.
The Be radial distribution function is compared with Fig. 1(c) of Wünsch *et al.*  The carbon PA-HNC data were provided by C. E. Starrett
(private communication; unpublished).

The average-atom/pseudoatom construction follows
:cite:t:`StarrettSaumon2013,StarrettSaumon2014`, and the default
finite-temperature jellium LFC follows :cite:t:`Chabrier1990`.  See
:doc:`the provenance, coordinate units, and data notice
</benchmarks/ion_structure_library>` for the scientific interpretation.
The script saves both figures under ``benchmarks/outputs/ion_structure_library/figures``.

Recorded results
----------------

.. include:: /_static/gallery_results/plot_ion_structure_library/results.rst

Reproducing the MD curves also requires LAMMPS and MPI and can take hours.
The average-atom calculations use the default radial resolution and SCF tolerances.
