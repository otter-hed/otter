Parameter grids for interpolation
=================================

Otter can calculate a fixed composition over electron temperature, mass
density and :math:`\alpha=T_i/T_e`, and export the results to HDF5.
At each grid point, Otter solves the full and external average atoms, then QOZ/HNC.
This tool builds on Julian Lütgert's parameter-grid contribution.

Install and run
---------------

From the repository root, install the optional HDF5 dependency:

.. code-block:: bash

   poetry install -E grid

Create a configuration file, for example ``carbon_grid.json``:

.. code-block:: json

   {
     "workflow": {"formula": "C"},
     "temperature_ev": [20.0, 50.0],
     "rho_g_cc": [2.0, 4.0],
     "alpha": [0.5, 1.0, 1.2],
     "k": {"min": 0.2, "max": 10.0, "points": 300}
   }

Run the calculation with two independent workers:

.. code-block:: bash

   poetry run python tools/grid_calculation.py carbon_grid.json carbon_grid.h5 --workers 2

``poetry run python -m otter.grid`` accepts the same arguments.
Use ``--workers`` (default 1) to run grid points concurrently. Each worker
evaluates species serially. In ``aa_overrides`` and ``species_overrides``, omit
``cont_n_jobs`` and ``bound_table_n_jobs`` or set them to ``1``. Memory use
grows with the number of simultaneous states.

The terminal prints state indices, completion times and errors. Full SCF
progress is written to ``carbon_grid.h5.logs/i_j_k.log``; the indices select
the temperature, density and alpha axes, respectively.

Use ``--resume`` to retry failed or unfinished states:

.. code-block:: bash

   poetry run python tools/grid_calculation.py carbon_grid.json carbon_grid.h5 --workers 2 --resume

Completed states are retained. Resume requires identical configuration,
Otter source and numerical dependency versions. Stored state coordinates,
k coordinates, composition and units are also checked against the configuration.
Use a new filename for a different configuration or Otter version.

Composition and numerical settings
----------------------------------

The grid's ``workflow`` object holds the fixed :class:`otter.Plasma` inputs.
For example:

.. code-block:: json

   "workflow": {"formula": "CH1.36"}

Alternatively, give ``elements`` with ``counts`` or ``number_fraction``.
One file describes one composition. All three axes must be positive and
strictly increasing. Values of :math:`\alpha>1` are allowed.

The grid axis ``temperature_ev`` supplies ``Plasma.Te_ev`` at each point.
Otter sets ``Ti_ev`` to ``alpha * Te_ev``. Keep both temperatures and
``rho_g_cc`` outside ``workflow``.
``allow_unconverged_aa`` and ``allow_unconverged_root`` must remain ``False``.

Numerical overrides use the same names as in ``otter.Plasma``.
For example, a radial-resolution check for CH2 can use:

.. code-block:: json

   "workflow": {
     "formula": "CH2",
     "aa_overrides": {"n_points": 8192},
     "species_overrides": {"C": {"bound_zero_tail_refine": true}},
     "qoz_linear_n_points": 8192
   }

``aa_overrides`` applies to all species; ``species_overrides`` sets options
for individual elements. These settings apply to every state in the file,
not to additional scan axes. Omitted parameters retain their defaults.
``manifest_json`` records the overrides and the settings used for each calculation.

For a TF calculation, select observables without orbitals:

.. code-block:: json

   {
     "workflow": {"formula": "CH2", "electronic_model": "tf"},
     "temperature_ev": [20.0],
     "rho_g_cc": [2.0],
     "k": {"min": 0.2, "max": 10.0, "points": 300},
     "outputs": ["Sii", "q", "f", "Zbar", "Zstar", "v_ei_k", "v_ei_r"]
   }

Solver and output grids
-----------------------

Each state has a QOZ/HNC radial grid and its corresponding Fourier grid,
returned as ``result["ion"]["r"]`` and ``result["ion"]["k"]``. In a mixture,
the species' AA densities are interpolated onto this shared radial grid
before QOZ/HNC is solved. This grid is shared among species at one state,
not necessarily among different temperatures or densities.

The HDF5 exporter calls the state's QOZ/HNC k grid its *native grid*.
It linearly resamples the completed spectra onto the requested *common
output grid*, ``axis/k``, for interpolation across state points. It does
not change the solver grids or construct a new radial grid. Equal array
lengths do not imply equal physical k coordinates.

``axis/k`` is fixed when the file is created; worker completion order does
not change it. Each spectral dataset has a ``k_path`` attribute naming its
coordinate dataset. For ``S_ii``, ``q``, ``f``, ``f_nl`` and ``v_ei_k`` at the file root,
this is ``/axis/k``. Native spectra must be paired with their own coordinates,
even when arrays from different states have equal lengths.

The requested k values must be positive and lie within every accepted native
interval. Out-of-range states fail with their native interval recorded in
the error. The exporter neither extrapolates spectra nor evaluates their
k=0 limit. To reach smaller k, increase ``workflow.qoz_pad_factor`` as
described in :doc:`state_exports`.
Increasing ``qoz_linear_n_points`` improves radial resolution and increases
the accessible maximum k.

The ``k`` value may also be an explicit list of positive, increasing
coordinates in inverse Bohr. Resampling does not establish convergence:
check the native QOZ and output resolutions for the intended interpolation.

Set ``save_native_spectra=True`` in ``GridConfig`` (or
``"save_native_spectra": true`` in JSON) to retain each state's original
``k`` and selected ``S_ii``, ``q``, ``f`` and ``v_ei_k`` spectra as well. These arrays
are not interpolated or truncated to the common interval. They include
the smallest positive k produced by that state's solver, not k=0.
This optional export increases the file size and is disabled by default.

Electron--ion potentials
-----------------------------

The default outputs include ``v_ei_k`` and ``v_ei_r`` for all species,
including pure elements. They are the QOZ electron--ion potentials,
:math:`V_{ei}(k)=q(k)/\chi_{ee}(k)` and its radial inverse transform.
The AA Kohn--Sham potential is a separate quantity.

``v_ei_k`` uses the common ``axis/k`` grid. By default, ``v_ei_r`` and its
radial coordinates are stored under ``native/t_r_a/v_ei_r`` and
``native/t_r_a/r`` for each completed state. This radial export is included
even when ``save_native_spectra=False``. The radial grid is shared among
species within one state and may differ between states.

To export the radial potential on a common grid, add ``r`` to the JSON:

.. code-block:: json

   "r": {"min": 0.05, "max": 10.0, "points": 500}

The Python interface accepts ``r=tuple(np.linspace(0.05, 10.0, 500))``.
Radii are in Bohr and must be positive, increasing and within every accepted
state's native radial interval. The exporter then writes ``axis/r`` and a
root ``v_ei_r`` dataset, using linear interpolation without extrapolation.
``save_native_spectra=True`` additionally retains the original radial
potential and coordinates. Both output grids are independent of the solver
grids; the radial potential is calculated on the full QOZ grid before export.
It is not reconstructed from the cropped or resampled HDF5 k data.

For the default radial export, select a species and state as follows:

.. code-block:: python

   import h5py

   with h5py.File("carbon_grid.h5", "r") as grid:
       index = (0, 0, 0)  # temperature, density, alpha
       if grid["diagnostics/status"][index] != 2:
           raise RuntimeError("The selected state is incomplete.")
       species = 0
       vk = grid["v_ei_k"]
       k = grid[vk.attrs["k_path"]][:]
       V_ei_k = vk[(species, slice(None), *index)]
       state = "_".join(map(str, index))
       vr = grid[f"native/{state}/v_ei_r"]
       r = grid[vr.attrs["r_path"]][:]
       V_ei_r = vr[species, :]

With a common r grid, read ``grid["v_ei_r"]`` using the same state indexing
as ``v_ei_k``; its ``r_path`` is ``/axis/r``. The species index follows
``axis/elements`` for any composition. Units are ``hartree * a0 ** 3`` for
``v_ei_k`` and ``hartree`` for ``v_ei_r``.

HDF5 layout
-----------

The schema is ``otter_grid_v2``. Dataset dimensions are:

.. list-table::
   :header-rows: 1

   * - Dataset
     - Shape
   * - ``S_ii``
     - ``(Ns, Ns, Nk, NT, Nrho, Nalpha)``
   * - ``q``, ``f``, ``v_ei_k``
     - ``(Ns, Nk, NT, Nrho, Nalpha)``
   * - ``v_ei_r`` (when a common r grid is specified)
     - ``(Ns, Nr, NT, Nrho, Nalpha)``
   * - ``native/t_r_a/v_ei_r`` (native radial export)
     - ``(Ns, Nr_native)``
   * - ``Z_bar``, ``Z_star``
     - ``(Ns, NT, Nrho, Nalpha)``
   * - ``f_nl``
     - ``(Ns, Norb, Nk, NT, Nrho, Nalpha)``
   * - ``E_nl``, ``orbitals_present``
     - ``(Ns, Norb, NT, Nrho, Nalpha)``
   * - ``diagnostics/status``, ``diagnostics/error``, ``diagnostics/elapsed_s``,
       ``diagnostics/attempts``, ``diagnostics/convergence``
     - ``(NT, Nrho, Nalpha)``

``axis`` contains ``T_e``, ``rho``, ``alpha``, ``k``,
``elements`` and ``counts``, plus ``r`` when specified. The ``number_fraction`` attribute of
``axis/elements`` gives the fixed species fractions in the same order
as the elements. It is not a scan axis.

Dataset attributes give axis labels and units. Read units with
``dataset.attrs["unit"]``; the attribute is a scalar string.
Energies and radial potentials are in Hartree (``"hartree"``); k is in
inverse Bohr (``"1/a0"``), r in Bohr (``"a0"``), and ``v_ei_k`` in
``"hartree * a0 ** 3"``.
For example, JaXRTS can read the coordinates as:

.. code-block:: python

   import h5py
   from jaxrts import ureg

   with h5py.File("carbon_grid.h5", "r") as grid:
       spectrum = grid["f"]
       coordinates = grid[spectrum.attrs["k_path"]]
       k = coordinates[:] * ureg(coordinates.attrs["unit"])
       k_angstrom = k.m_as(1 / ureg.angstrom)
       energy = grid["E_nl"][:] * ureg(grid["E_nl"].attrs["unit"])
       energy_ev = energy.m_as(ureg.electron_volt)

This reader runs in the JaXRTS environment; Otter is not required there.
``k_path`` selects the common or per-state coordinates without copying
the coordinate array into each spectrum.

``Z_bar`` is the QOZ ionization, and ``Z_star=n0/n_i_aa``
uses the AA-cell density, not a mixture's bulk partial ion density.

Orbital exports provide ``axis/orbitals/n`` and ``axis/orbitals/l``.
These are paired quantum numbers for one orbital dimension, not two
independent dimensions. ``f_nl``, ``E_nl`` and ``orbitals_present`` use
the axis label ``orbital`` and the attribute
``orbital_path="/axis/orbitals"``. The orbital axis grows as required, in the order
1s, 2s, 2p, 3s, 3p, 3d, and so on. Each element retains its own energies
and form factors. At a completed state, an absent level has zero
``f_nl``, NaN ``E_nl`` and ``orbitals_present=False``.
Summing ``f_nl`` over orbitals recovers ``f`` to numerical precision.
An energy of zero is not used to represent an absent state.
Do not interpolate missing energies across a pressure-ionization boundary.
The presence mask is also available when energies are not requested;
a zero form factor alone does not establish that an orbital is absent.

.. code-block:: python

   with h5py.File("carbon_grid.h5", "r") as grid:
       index = (0, 0, 0)
       if grid["diagnostics/status"][index] != 2:
           raise RuntimeError("The selected state is incomplete.")
       n = grid["axis/orbitals/n"][:]
       l = grid["axis/orbitals/l"][:]
       present = grid["orbitals_present"][(0, slice(None), *index)]
       energy_ha = grid["E_nl"][(0, slice(None), *index)]
       f_nl = grid["f_nl"][(0, slice(None), slice(None), *index)]
       f_1s = f_nl[(n == 1) & (l == 0) & present]

File attributes contain the schema and ``manifest_json``: the requested
scan, solver defaults, package version, source fingerprint and
dependency versions. The original native k range and convergence summary
are retained as JSON text in ``diagnostics/convergence``. This record
also contains native-grid metadata; it is not a single convergence flag.

``native/t_r_a`` holds the requested native data for one state, with
zero-based indices into ``T_e``, ``rho`` and ``alpha``. When native spectra
are enabled, its ``k`` is a one-dimensional array;
``f``, ``q`` and ``v_ei_k`` have shape ``(Ns, Nk_native)`` and
``S_ii`` has shape ``(Ns, Ns, Nk_native)``. Only requested spectra are stored.
Their ``k_path`` attributes reference ``/native/t_r_a/k``, not ``/axis/k``.
``f_nl`` remains on the common k axis. The first native spectral values,
including ``N=f+q`` when both are requested, are also recorded in
``diagnostics/convergence``. Failed states have no native group.

.. code-block:: python

   with h5py.File("carbon_grid.h5", "r") as grid:
       index = (0, 0, 0)
       if grid["diagnostics/status"][index] != 2:
           raise RuntimeError("The selected state is incomplete.")
       native = grid["native/0_0_0"]
       k_native = native["k"][:]
       N_native = native["f"][:] + native["q"][:]
       print(k_native[0], N_native[:, 0])

Existing files with mismatched coordinates must be rebuilt from the original
per-state coordinates and spectra. Changing a shared axis alone does not
resample the data. If the original coordinates are unavailable, recalculate
the affected states.

Check completion before interpolation
-------------------------------------

Status codes are 0 (pending), 1 (running), 2 (complete) and 3 (failed).
Uncomputed or failed common-grid data are NaN; native groups are absent.
The file's ``complete``
attribute becomes true only when every state is complete; a run with
failures exits with a nonzero status.

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("carbon_grid.h5", "r") as grid:
       if not np.all(grid["diagnostics/status"][:] == 2):
           raise RuntimeError("The parameter grid contains unfinished states.")
       k = grid["axis/k"][:]
       k_unit = grid["axis/k"].attrs["unit"]  # "1/a0"
       S_ab = grid["S_ii"][:]
       Zbar = grid["Z_bar"][:]
       q = grid["q"][:]
       f = grid["f"][:]

For native AA densities, wavefunctions and Kohn--Sham potentials,
use :doc:`portable per-state NPZ files <state_exports>`.

Earlier HDF5 files
------------------

The potential datasets are additions to ``otter_grid_v2``. Existing spectra,
charges, orbital fields and their coordinates retain their names and shapes.
Older files may lack the potential datasets. Explicit ``outputs`` selections
remain supported; add ``v_ei_k`` and ``v_ei_r`` to export them.

Files using ``otter_grid_v1`` remain readable with h5py.
The physical datasets and their dimensions are unchanged; metadata paths
and unit encoding differ:

.. list-table::
   :header-rows: 1

   * - v1
     - v2
   * - Root ``status``, ``error``, ``elapsed_s``, ``attempts``
     - The same names under ``diagnostics/``
   * - ``diagnostics_json``
     - ``diagnostics/convergence``
   * - ``orbital_present``
     - ``orbitals_present``
   * - ``axis/n``, ``axis/l``
     - ``axis/orbitals/n``, ``axis/orbitals/l``
   * - ``axis/number_fraction`` dataset
     - ``axis/elements`` attribute ``number_fraction``
   * - One-entry unit arrays
     - Scalar unit strings
   * - Energy unit ``"Ha"``
     - ``"hartree"`` (same numerical values)

The old ``axis/orbitals`` string dataset is replaced by the group
containing ``n`` and ``l``; orbital names can be derived from these numbers.
A reader supporting both layouts should select paths using the file's
``schema`` attribute and accept both unit encodings:

.. code-block:: python

   import h5py
   import numpy as np

   def unit_string(dataset):
       value = np.asarray(dataset.attrs["unit"])
       if value.ndim > 1 or value.size != 1:
           raise ValueError("Expected one unit string.")
       unit = value.reshape(-1)[0]
       if isinstance(unit, bytes):
           unit = unit.decode("utf-8")
       if not isinstance(unit, str):
           raise ValueError("Expected a unit string.")
       return "hartree" if unit == "Ha" else unit

   with h5py.File("carbon_grid.h5", "r") as grid:
       schema = grid.attrs["schema"]
       if schema not in ("otter_grid_v1", "otter_grid_v2"):
           raise ValueError(f"Unsupported grid schema: {schema}")
       status_path = "status" if schema == "otter_grid_v1" else "diagnostics/status"
       if not np.all(grid[status_path][:] == 2):
           raise RuntimeError("The parameter grid contains unfinished states.")
       k_unit = unit_string(grid["axis/k"])

Read scalar units with ``attrs["unit"]``; indexing with ``[0]`` returns
only the first character. No file is migrated in place.
Resuming requires v2 and the same source, configuration and
numerical dependency versions; continue an older run with the code that
created it, or start a new file with the current code.

Python interface
----------------

.. code-block:: python

   import numpy as np
   from otter.grid import GridConfig, run_grid

   if __name__ == "__main__":
       config = GridConfig(
           workflow={"formula": "C"},
           temperature_ev=(20.0, 50.0),
           rho_g_cc=(2.0, 4.0),
           alpha=(0.5, 1.0, 1.2),
           k=tuple(np.linspace(0.2, 10.0, 300)),
       )
       summary = run_grid(config, "carbon_grid.h5", workers=2)
       print(summary)

The main guard is required for spawned worker processes. In notebooks, run
the command-line entry point in a subprocess.
