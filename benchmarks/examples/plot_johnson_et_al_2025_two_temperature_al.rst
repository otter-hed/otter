Two-temperature aluminium: Johnson et al. (2025)
=================================================

Figure 2 of :cite:t:`JohnsonEtAl2025` gives the aluminium pair distribution
function :math:`g_{ii}(r)` at 2.7 g/cm³, with :math:`T_i=1` eV and
:math:`T_e=1,\ 3,\ 10,\ 30` eV. Markers show the published 2TTCP
HNC+bridge, DFT-MD and YOCP HNC+bridge results.

At each electron temperature the Otter HNC and Rosenfeld–Ashcroft VMHNC
calculations use the same ion–ion pair potential. VMHNC uses
a hard-sphere bridge with a variational packing fraction
(:cite:t:`Faussurier2004`). Johnson's YOCP curve uses the Yukawa bridge
of :cite:t:`DaughtonMurilloThode2000`. The spherical pseudoatom approximation
limits the description of directional bonding at low temperature.

The horizontal axis gives the ion separation in Bohr, as in the published
figure. See :doc:`the benchmark notes </benchmarks/johnson_et_al_2025_two_temperature_al>`
for the definitions of the bridge models.

The recorded results use ``OTTER_RUN_JOHNSON_SAME_POTENTIAL_MD=0``.
The optional MD comparison samples 2048 ions with
:math:`\Delta t=\max(0.005\omega_p^{-1},0.01\,\mathrm{fs})`;
:math:`50\omega_p^{-1}` NVT equilibration followed by
:math:`500\omega_p^{-1}` NVE production.  It requires ``lmp`` and ``mpirun``.

The project maintainer digitized the publication curves from Fig. 2(a)--2(d).
They are distributed with article/panel attribution and license status
``NOASSERTION``.
See :doc:`the provenance and reuse notice
</benchmarks/johnson_et_al_2025_two_temperature_al>`.

Recorded results
----------------

.. include:: /_static/gallery_results/plot_johnson_et_al_2025_two_temperature_al/results.rst

The :download:`LAMMPS protocol <../../../../src/otter/data/reference_data/johnson_et_al_2025_two_temperature_al/johnson_al_rdf.in>`
specifies the optional trajectory sampling procedure.

Set ``TE_VALUES_EV`` to vary the electron temperature at fixed ``TI_EV``.
At each temperature, :meth:`otter.Plasma.solve_from_electronic` lets HNC
and VMHNC use the same electronic state.
