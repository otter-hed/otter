# Contributing to Otter

Contributions are reviewed for implementation, numerical consistency and
physical validity.

## Development setup

Use Python 3.12 or newer and Poetry 2.1 or newer. Install the locked runtime,
tests, and documentation tools:

```bash
poetry install
```

Run the fast regression suite and strict documentation build:

```bash
poetry run pytest -q
poetry run make -C docs strict
```

On Windows without `make`, use
`poetry run python -m sphinx -E -a -W --keep-going -b html docs/source docs/build/html`.

## Change requirements

- Keep model defaults conservative. Diagnostic approximations must be explicit
  options and clearly labelled in result metadata.
- Add focused tests for each numerical invariant or failure mode.
- For physics changes, add or update a benchmark with a citable source,
  immutable input data, units, provenance, and quantitative metrics.
- Run full average-atom calculations in scientific benchmarks. Use small
  test cases for unit tests and recorded results for documentation builds.
  Public examples and benchmarks calculate from physical inputs when run;
  they must not require bundled Otter NPZ files. Commit reviewed presentation
  assets and provenance, not generated NPZ or restart caches. Private baseline
  checks may additionally validate local archives and their hashes.
- Do not hide failed common-chemical-potential, charge-closure, or HNC solves by
  clipping or silently returning a best-effort result.
- Add the primary literature citation near the implementation and to
  `src/otter/literature.bib`.
- Keep generated Sphinx pages, calculation caches, and local environments out
  of version control. Reviewed figures and recorded output under
  `docs/source/_static/gallery_results` are presentation assets: refresh them
  together from accepted calculations and verify their source fingerprints.

The validation policy is in `docs/source/benchmarks/validation_policy.rst`.

## Pull requests

Keep each pull request focused. In the description, state:

1. the physical or engineering problem;
2. the model equations or references affected;
3. tests and benchmark states run;
4. any changes to defaults, schemas, or numerical tolerances;
5. known validity limits.

Changes to public result schemas or model defaults require a changelog entry.
Before publishing, run `poetry run python tools/check_public_release.py`
and resolve any reported errors.
