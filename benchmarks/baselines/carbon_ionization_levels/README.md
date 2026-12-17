# Carbon ionization/level gallery state

This directory contains project-generated Otter output for
`benchmarks/runners/gallery/plot_bethkenhagen_et_al_2020_carbon_ionization.py`.  The archives below document earlier carbon scans.

The v3 archive stores one 4096-point full-AA density scan for carbon at
\(T_e=100\) eV: \(\bar Z=Z-Q_{\rm ion}(R_{\rm WS})\),
\(Z^*=n_e^0/n_i\), the chemical potential, and the 1s/2s/2p/3s/3p/3d energies relative
to the asymptotic continuum edge \(E_{\rm cut}=0\). These two mean-ionization
definitions are diagnostics rather than unique observables; their distinct
pressure-ionization behaviour is discussed by Starrett *et al.* (2019),
Sec. 4.2. The September 2026 scan independently recomputed all 84 AA states
from 0.1 through 450 g/cc with `bound_occ_mode="fd"`. All passed the full-SCF
check: 82 are threshold-resolved, while 4.6 and 300 g/cc are marginal; none
is unresolved. SCF convergence is not the same as threshold reliability.
The archive also stores
each displayed shell's direct contribution to \(Q_{\rm ion}(R_{\rm WS})\),
including the Starrett--Saumon pressure-ionization and radial-cutoff weights.
The 3s branch is stored through 0.45 g/cc and absent at 0.50 g/cc. This
brackets the sampled branch endpoint rather than defining an exact physical
pressure-ionization density. The 3p and 3d branches are displayed only where
the stored level mask permits them. Shallow-level values
are omitted when their numerical threshold classification is marginal or
unresolved; these classifications are stored per state in the NPZ, not drawn
as plot annotations.

The `C_Te100eV_dos_84_densities.npz` record contains the WS continuum DOS
on each state's native energy grid, the WS radius, and resolved bound
energies for the 84 densities. The method and checksum are recorded under
`density_dos` in the manifest.

In Otter 0.4.5, the Example Gallery and the Bethkenhagen benchmark shared
the 84-state ionization scan recorded under `example_scan`. The updated
Numerov results come from fresh runs of both scripts. Their ionization
values agree at all 84 densities. Five states have marginal shallow levels.
See the [gallery manifest](../../../docs/source/_static/gallery_results/manifest.json)
for the calculation and rendering records.

## Reproducing the scan

From the repository root, run the Otter example or the Bethkenhagen comparison:

~~~bash
poetry run python examples/runners/plot_carbon_ionization_levels.py
poetry run python benchmarks/runners/gallery/plot_bethkenhagen_et_al_2020_carbon_ionization.py
~~~

The benchmark compares the two Otter ionization measures with the published curves.
To save the same density grid with orbital diagnostics under
`benchmarks/outputs/carbon_ionization_levels/`, run
`poetry run python benchmarks/runners/regenerate_carbon_ionization_levels.py`.

Method context:

- Starrett and Saumon, *High Energy Density Physics* **10**, 35–42 (2014),
  DOI [10.1016/j.hedp.2013.12.001](https://doi.org/10.1016/j.hedp.2013.12.001).
- Starrett *et al.*, *Computer Physics Communications* **235**, 50–62 (2019),
  DOI [10.1016/j.cpc.2018.10.002](https://doi.org/10.1016/j.cpc.2018.10.002).
