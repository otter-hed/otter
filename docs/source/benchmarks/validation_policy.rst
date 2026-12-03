Benchmark data and provenance
=============================

Reference data
--------------

``src/otter/data/reference_data`` contains cited literature coordinates, units
and provenance manifests. These are inputs to the comparisons, not Otter
calculation outputs. Reuse conditions are recorded per dataset.

Reproduction
------------

Download the runner from the benchmark page and run it with Otter installed.
The runner calculates the selected states and saves the results under
``benchmarks/outputs``. The input block specifies the thermodynamic conditions
and any changes to the solver defaults. MD comparisons require LAMMPS and MPI.
The Schörner LDA/PBE comparison also requires the Libxc bindings.

The NPZ files record units, configuration and convergence diagnostics.

Documentation builds
--------------------

Gallery pages display recorded figures, tables and terminal output. These
presentation assets are not solver inputs. Their file hashes and capture
provenance are recorded in ``docs/source/_static/gallery_results/manifest.json``.
Sphinx does not execute AA or MD calculations. Numerical differences between runs can reflect a change in solver version
or statistical variation between MD trajectories.

Numerical archives and full development caches are excluded from the public
source export. Private accepted-result manifests can be retained for audit;
the default calculation does not read their NPZ files. The public-export
check rejects NPZ files anywhere in the exported source tree.

Validation
----------

Unit tests check solver interfaces, reference-data formats and documentation
builds. Calculations at the benchmark states test electronic convergence,
resolution of levels near the continuum threshold and ionic residuals.
MD benchmarks also report energy drift and sampling uncertainty.
