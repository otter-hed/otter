Reproducing examples and benchmarks
===================================

Running a download
------------------

Download the Python file from the example or benchmark page. In the directory
where you want to save the results, use the Python environment containing the
matching version of Otter (see :doc:`../installing`). For example::

   python plot_al_full_workflow.py

Each script calculates fresh results. Otter supplies the benchmark reference
tables and their source manifests. The example runners live in ``examples/runners/`` and the benchmark runners in
``benchmarks/runners/gallery/``. Figures and numerical results are written
under ``benchmarks/outputs/`` in the working directory.

Set the element or composition in the **User input** block. Use ``RHO_G_CC``
for a single density (g/cm³) and ``RHO_VALUES_G_CC`` for a density scan.
Use ``TE_EV`` for one electron temperature and ``TI_EV`` for one ion
temperature. Ionic-structure calculations need both. Temperature scans
use ``TE_VALUES_EV`` and, when needed, ``TI_VALUES_EV``.
The temperature lists are paired in order. At thermal equilibrium, set
``TI_VALUES_EV = TE_VALUES_EV``. Benchmarks specified in kilokelvin use
``TE_VALUES_KK`` and ``TI_VALUES_KK``.

LAMMPS benchmarks group their trajectory settings in ``MD_SETTINGS``
(atom count, timestep, run length and MPI allocation).

Use ``over_write`` to change solver defaults. For example, an electronic-only
runner accepts ``{"cont_e_tol": 0.001}``. In a plasma workflow, use
``{"aa_overrides": {"cont_e_tol": 0.001}}``. Model-specific settings are
labelled in the input block.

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

The batch tool runs the maintained dataset producers:

.. code-block:: bash

   poetry run python tools/recompute_all_data.py --list
   poetry run python tools/recompute_all_data.py --only al_full_workflow

Omit ``--only`` to run all listed datasets. Results go to
``benchmarks/outputs``; existing baselines are retained. This batch excludes
MD by default. Run the page's gallery script to calculate and plot a full
comparison, including MD where required.

MD and other optional dependencies
-----------------------------------

Pages containing MD require LAMMPS/MPI and may take hours. Their normal
reproduction path first calculates new Otter electronic states and pair
potentials, then runs MD and analyzes its trajectory. Install Libxc for the
LDA/PBE comparisons. Adjust the script's explicit MD CPU allocation to the
available machine resources before starting it.

Recorded website results
--------------------------

HTML contains reviewed figures, tables and recorded terminal output. Running
a script produces local numerical results; it does not automatically replace
the website's accepted results. Sphinx builds do not run AA or MD.
Historical MD overlays are labelled as such; fresh calculations with the
current electronic potential need not reproduce those old MD curves exactly.
