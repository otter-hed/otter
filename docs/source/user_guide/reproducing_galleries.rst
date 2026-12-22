Reproducing examples and benchmarks
===================================

Running a download
------------------

Download the Python file from the example or benchmark page. In the directory
where you want to save the results, use the Python environment containing the
matching version of Otter (see :doc:`../installing`). For example::

   python plot_al_full_workflow.py

Each script calculates fresh results under ``benchmarks/outputs/``.
Otter supplies the reference tables and their source manifests.
The scripts live in ``examples/runners/`` and ``benchmarks/runners/gallery/``.

In the **User input** block, use ``ELEMENT`` for one element or ``FORMULA``
for a mixture such as ``"CH1.36"``. The script passes these values by keyword
to :class:`otter.Plasma` and calls :meth:`~otter.Plasma.solve`.
See :doc:`../quickstart` for an example.

Use ``RHO_G_CC`` for a single density (g/cm³) or ``RHO_VALUES_G_CC`` for a
scan. Set ``TE_EV`` for electrons and ``TI_EV`` for ions. Temperature scans
pair ``TE_VALUES_EV`` and ``TI_VALUES_EV`` in order. At equilibrium, set
``TI_VALUES_EV = TE_VALUES_EV``. Kilokelvin scans use ``TE_VALUES_KK``
and ``TI_VALUES_KK``.

LAMMPS benchmarks group their trajectory settings in ``MD_SETTINGS``
(atom count, timestep, run length and MPI allocation).

For :class:`otter.Plasma`, put average-atom settings in
``over_write["aa_overrides"]``. Scripts that call
:class:`otter.electronic.FullExternalConfig` directly take those settings
in ``over_write`` itself, for example ``{"cont_e_tol": 0.001}``.

The :doc:`carbon density-scan example </gen_examples/plot_carbon_ionization_levels>`
plots the 100 eV electronic results. The :doc:`carbon resonance benchmark </benchmarks/gen_benchmarks/plot_carbon_resonance_dos>`
checks the electron count in a narrow energy window at 1 eV.

On a desktop, plots open through Matplotlib's configured interactive backend
(for example, TkAgg or QtAgg). On a headless server, run with ``MPLBACKEND=Agg``
and open the saved PNG/PDF files; that backend does not create windows.

Notebook and ZIP downloads
--------------------------

The notebook includes the same editable Python script. Select the kernel
containing Otter, edit the user inputs and run the cells in order. The notebook
launches the script in a separate process and saves its figures. The ZIP
contains both formats. Run either one from a writable directory.

.. list-table::
   :widths: 76 12 12

.. gallery-download-table

Batch recalculation
-------------------

List the available calculations or run a single example by name.

.. code-block:: bash

   poetry run python tools/recompute_all_data.py --list
   poetry run python tools/recompute_all_data.py --only al_full_workflow

Omit ``--only`` to run all listed calculations. Results go to
``benchmarks/outputs/``. The batch command skips MD by default.
Run the script on the example page to include MD and plot the comparison.

MD and other optional dependencies
-----------------------------------

Pages containing MD require LAMMPS/MPI and may take hours. Their normal
reproduction path first calculates new Otter electronic states and pair
potentials, then runs MD and analyzes its trajectory. Install Libxc for the
LDA/PBE comparisons. Adjust the script's explicit MD CPU allocation to the
available machine resources before starting it.

Recorded website results
--------------------------

The figures, tables and terminal output on each page come from recorded
calculations. Building the documentation does not run AA or MD.
Downloaded scripts calculate new results on your machine. Where a figure
identifies MD curves computed with earlier pair potentials, your curves
may differ if you use the current potentials.
