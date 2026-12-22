Equilibrium aluminium structure factors: Schörner et al. (2022)
================================================================

The static ion structure factor :math:`S_{ii}(k)` is compared with DFT-MD
data from Fig. 2 of :cite:t:`SchornerEtAl2022` for aluminium at two
equilibrium states: 1 eV at 4.712 g/cm³ and 5 eV at 8.1 g/cm³.
At each state, Otter calculates a pair potential using LDA-PW92 and a second
using PBE. For each potential, HNC and Rosenfeld–Ashcroft VMHNC
provide two estimates of :math:`S_{ii}(k)`.

The published curves have a vertical offset. Both were digitized using the
5 eV ordinate scale. Adding 1.5 to the digitized 1 eV values restores the
ordinate for that curve. See :doc:`the benchmark notes
</benchmarks/schorner_et_al_2022_al_sii>` for the comparison procedure.

Recorded results
----------------

.. include:: /_static/gallery_results/plot_schorner_et_al_2022_al_sii/results.rst

The recorded results use ``OTTER_RUN_SCHORNER_SAME_POTENTIAL_MD=0``.
The electronic calculations require Libxc. Optional MD requires LAMMPS and MPI.

For each ``xc_model``, the script passes the same ``result["electronic"]``
to :meth:`otter.Plasma.solve_from_electronic` when changing the closure.
