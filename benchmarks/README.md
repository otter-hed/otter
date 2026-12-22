# Otter benchmarks

Download the runner from a benchmark page and run it with Otter installed.
From the repository root, run the same scripts with Poetry.

```bash
poetry run python benchmarks/runners/gallery/plot_doppner_2023_be_ionization.py
poetry run python benchmarks/runners/gallery/plot_ch2_hnc_md.py
```

The second command includes LAMMPS MD and can take hours. LAMMPS and MPI must
be installed; the Schörner LDA/PBE comparison also needs the Libxc extra.
In **User input**, set the composition, density and temperatures. The
ion-structure scripts pass these to `otter.Plasma` by keyword and call
`plasma.solve()`. Electronic diagnostics use the average-atom solver directly.

The Schörner, Argha Roy and single-species Starrett runners save new numerical
results under `states/` in the benchmark output directory. Batch calculations
save archives and checksums under `gallery_recomputed/`.

## Directory layout

- `src/otter/data/reference_data/` (in the Otter package): cited literature coordinates and attribution manifests.
- `examples/`: scientific descriptions for the benchmark pages.
- `runners/gallery/`: the standalone scripts linked on those pages.
- `runners/`: batch calculations and comparison tools.
- `outputs/`: local results, logs and figures.
- `baselines/`: optional reference archives for comparison.

The documentation shows recorded figures, tables and terminal output.
Building it does not run AA or MD.

Local NPZ files contain units, selected fields, physical inputs, configuration
and convergence metadata. Failed calculations raise an error. Optional cache
modes require local data and are disabled by default.

Use `poetry run python tools/recompute_all_data.py --list` to list the batch
calculations. Select one with `--only <name>`. To generate figures too, run
the corresponding gallery script. See the [tools guide](../tools/README.md)
for batch options.

Run `poetry run pytest -q benchmarks/runners/test_resonance_workflows.py`
to check hydrogen state reuse, DOS archiving and the iron resonance on two
energy meshes. The independent carbon peak benchmark runs with
`poetry run python benchmarks/runners/check_carbon_resonance.py`.

With the Libxc extra, run
`poetry run python benchmarks/runners/check_bound_numerov.py` to check
the 10 eV Be and Al bound states. The runner compares full and reused
AA tables and solves the radial equation on each final potential by
independent collocation. The kinetic check includes the surface term at
the positive inner radius. All reference energies are in Hartree.

The CH₂ runner uses `otter.ionic.md` to sample the Otter pair potentials
with LAMMPS and calculate partial radial distribution functions and static
structure factors. Run `benchmarks/runners/gallery/plot_ch2_hnc_md.py` to
reproduce the comparison.

Literature-derived data are not covered by Otter's software license unless
their manifest explicitly says otherwise. Check the [reference-data notice](../src/otter/data/reference_data/README.md)
and each dataset's attribution/reuse notice.
