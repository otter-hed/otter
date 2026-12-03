Quick start
===========

Google Colab
------------

The Colab notebook calculates the orbitals, electron density, pair potentials
and ion correlations of aluminium at 8.1 g/cm³ and :math:`T_e=T_i=1` eV.
The :doc:`gallery example <gen_examples/plot_al_full_workflow>` also plots
the density of states.

.. raw:: html

   <p><a href="https://colab.research.google.com/github/otter-hed/otter/blob/main/notebooks/00-otter_intro.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></p>

Single-species aluminium
------------------------

Run the :download:`single-species workflow
<../../examples/single_species_workflow.py>` from the repository root:

.. code-block:: console

   $ poetry run python examples/single_species_workflow.py

The default state is Al at :math:`8.1\,\mathrm{g\,cm^{-3}}` and
:math:`T_e=T_i=15\,\mathrm{eV}`.  The input block controls the state and output.
The script plots the electronic density, effective potential,
:math:`g_{ii}(r)`, :math:`S_{ii}(k)`, and :math:`V_{ii}`/:math:`V_{ei}` in
real and reciprocal space. The pair-potential panels use symmetric logarithmic
axes to display both signs over their full range. A separate DOS figure shows
bound energies and the continuum DOS inside the Wigner–Seitz sphere.
With ``SAVE_FIGURES = True``, it is saved as ``outputs/single_species_dos.png``
and ``outputs/single_species_dos.pdf``.

Use ``over_write`` in the input block to change solver settings. Quantum SCF
options go under ``over_write["aa_overrides"]``. See
:doc:`user_guide/quantum_defaults`.

With ``SAVE_NPZ = True``, the same calculation saves its continuum DOS inside
the Wigner–Seitz sphere. To read the default aluminium result:

.. code-block:: python

   import numpy as np

   with np.load("outputs/al_rho8p1_T15_state.npz", allow_pickle=False) as state:
       energy_ha = state["species_0_dos_cont_ws_energy_ha"]
       dos_per_ha = state["species_0_dos_cont_ws"]

The :doc:`iron DOS example <gen_examples/plot_iron_resonance_dos>` also saves
the spectrum on a finer grid around each resonance, with its width and occupied area.

For the bound orbitals, bound and continuum DOS, and Rayleigh weight, run
the complete aluminium example::

   poetry run python examples/runners/plot_al_full_workflow.py

That example uses :math:`T_e=T_i=1\,\mathrm{eV}` at the same density.

For a strongly coupled one-component ion fluid, the optional
Rosenfeld--Ashcroft closure is selected in the same configuration:

.. code-block:: python

   config = PlasmaWorkflowConfig(
       elements=["Al"],
       temperature_ev=5.0,
       ion_temperature_ev=5.0,
       rho_g_cc=8.1,
       hnc_bridge_model="rosenfeld_ashcroft",
   )

This runs variational modified HNC and reports the self-consistent hard-sphere
packing fraction as ``result["ion"]["vmhnc_eta"]``.  The implementation uses
the bridge-universality ansatz of :cite:t:`RosenfeldAshcroft1979`, the exact
Percus--Yevick hard-sphere reference of :cite:t:`Wertheim1963,Thiele1963`, and
the variational criterion of :cite:t:`Rosenfeld1986` in the form given by
:cite:t:`Faussurier2004`, Eqs. (6)--(7). Otter selects a local free-energy
minimum by bracketing a negative-to-positive derivative crossing.
This is not IEMHNC: IEMHNC maps a simulation-derived OCP bridge onto a Yukawa
one-component plasma (YOCP) along an isomorph
:cite:p:`IyetomiOgataIchimaru1992,ToliasLuccoCastello2019`, whereas VMHNC
determines a hard-sphere packing fraction variationally.
Plain HNC is the default. VMHNC currently supports single-component systems only.

Mixtures
--------

Run the :download:`mixture workflow <../../examples/mixture_workflow.py>`:

.. code-block:: console

   $ poetry run python examples/mixture_workflow.py

Set ``FORMULA`` to specify the mixture. The example uses Thomas–Fermi electrons
for C₁₀H₈O₄ and plots the six distinct ion pairs.

Runtime output
--------------

The default report shows the state definition, Wigner--Seitz radius,
``d_n`` and ``d_v`` during SCF, the converged chemical potential, bound-level
tables, and elapsed time.  Set ``debug=True`` in
:class:`otter.PlasmaWorkflowConfig` for charge, continuum, tail-matching,
mixer, and timing diagnostics.  Set ``show_progress=False`` for quiet runs.

The default adaptive quantum SCF summary lists the
number of detections just after the bound levels. Each row gives the angular
momentum channel, the peak energy in the partial DOS inside the Wigner--Seitz
sphere, and its full width at half maximum (FWHM), both in Ha.
An unresolved position or width is printed as ``unresolved``. When the quantum
solve supplies no peak data, the summary prints ``unavailable``.
See the :doc:`iron DOS and resonance <gen_examples/plot_iron_resonance_dos>`
and the :doc:`occupied carbon peak <benchmarks/gen_benchmarks/plot_carbon_resonance_dos>`.

Access and export results
-------------------------

The workflow returns electronic and ionic results in separate dictionaries:

.. code-block:: python

   result = solve_plasma_workflow(config)
   for entry in result["electronic"]["species"]:
       aa = entry["result"]
       print(entry["element"], aa["zbar_partition"], aa["zstar"])
   ion = result["ion"]

   k = ion["k"]
   q_k = ion["q_k"][0]
   f_k = ion["f_k"][0]
   G_k = ion["G_ee_k"]
   v_ie_k = ion["v_ie_k"][0]
   g_ii = ion["gij_r"][0, 0]
   s_ii = ion["sij_k"][0, 0]

The electronic loop applies to any number of species. The ionic quantities
above are for aluminium. Field definitions, array dimensions and version
compatibility are documented in :doc:`user_guide/state_exports`.

Set ``save_state_npz=True`` in :class:`otter.PlasmaWorkflowConfig` to save a
portable ``.npz`` archive.  Array names, shapes, units, interaction channels,
and the standalone save/load API are documented in
:doc:`user_guide/state_exports`.

Runtime and cached electronic structure
---------------------------------------

Quantum continuum calculations can be slow near pressure ionization.  The
function
:func:`otter.continue_plasma_workflow_from_electronic_result` can reuse a
validated electronic result while changing QOZ/HNC controls.

Assess charge closure, SCF convergence, HNC residuals and model applicability
before using the results. See :doc:`benchmarks/index` for validation cases.

Consistent PNG and PDF figures
------------------------------

``save_figure`` writes PNG and PDF files from the same Matplotlib figure:

.. code-block:: python

   import matplotlib.pyplot as plt
   from otter.plotting import save_figure, set_style

   set_style("thesis", palette="bing")
   fig, ax = plt.subplots()
   ax.plot(ionic["k"], ionic["sij_k"][0, 0])
   ax.set(xlabel=r"$k$ [Bohr$^{-1}$]", ylabel=r"$S_{ii}(k)$")

   paths = save_figure(fig, "outputs/al_sii")
   print(paths["png"], paths["pdf"])
   plt.show()
