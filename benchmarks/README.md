# Otter benchmarks

Download the runner from a benchmark page and run it with Otter installed.
To run the same scripts from a source checkout:

```bash
poetry run python benchmarks/runners/gallery/plot_doppner_2023_be_ionization.py
poetry run python benchmarks/runners/gallery/plot_ch2_hnc_md.py
```

The second command includes LAMMPS MD and can take hours. LAMMPS and MPI must
be installed; the Schörner LDA/PBE comparison also needs the Libxc extra.
The input block gives the composition, density, temperatures and solver options.

The Schörner, Argha Roy and single-species Starrett runners save new numerical
results in the benchmark output directory under `states/`. Their batch producers
write the checksummed candidate archives under `gallery_recomputed/`.

## Directory layout

- `src/otter/data/reference_data/` (in the Otter package): cited literature coordinates and attribution manifests.
- `examples/`: scientific descriptions for the benchmark pages.
- `runners/gallery/`: the standalone scripts linked on those pages.
- `runners/`: batch calculation and review tools.
- `outputs/`: locally generated numerical results, logs and figures (not public).
- `baselines/`: private accepted numerical archives and provenance for development.

Documentation uses recorded figures, tables and terminal text under
`docs/source/_static/gallery_results/`. Sphinx displays these assets without
running AA or MD. After recalculation, review the outputs and refresh the
figures, tables, terminal text and provenance together.

Local NPZ files contain units, selected fields, physical inputs, configuration
and convergence metadata. Failed calculations raise an error. Optional cache
modes require local data and are disabled by default.

Use `poetry run python tools/recompute_all_data.py --list` to list the batch
recalculation tasks, and `--only <name>` to select a task. This command produces
candidate datasets; gallery scripts also render their figures. See
[`tools/README.md`](../tools/README.md) for data promotion and documentation tools.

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

Solver profiling and exploratory diagnostics belong in `tools/diagnostics/`,
not the scientific benchmark gallery.
