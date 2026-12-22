Quick start
===========

Solve a plasma
--------------

.. code-block:: python

   import otter

   plasma = otter.Plasma(
       formula="Al",
       rho_g_cc=8.1,
       Te_ev=15.0,
       Ti_ev=15.0,
   )
   result = plasma.solve()

The aluminium sample has a mass density of 8.1 g/cm³ and electron and ion
temperatures of 15 eV. For a mixture at the same conditions, change only
``formula`` to ``"CH1.36"``. Pass all inputs by keyword.

Omit ``Ti_ev`` for electronic structure alone (``result["ion"] is None``).
The default ``run_mode="full+ext"`` calculates the full and external states.
Use ``run_mode="full"`` for the full state alone.

Read the result
---------------

Species follow the formula order. For aluminium, index ``0`` selects Al
and ``[0, 0]`` selects the Al–Al pair.

.. code-block:: python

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

Pure elements and mixtures use the same array axes. The local-field
correction ``G_ee_k`` is common to all species.

Set ``save_state_npz=True`` on :class:`otter.Plasma` to save a portable
archive. See :doc:`user_guide/state_exports` for fields, dimensions, units
and the save/load functions.

Single-species aluminium
------------------------

Run the :download:`aluminium example <../../examples/single_species_workflow.py>`
from the repository root:

.. code-block:: console

   $ poetry run python examples/single_species_workflow.py

At :math:`8.1\,\mathrm{g\,cm^{-3}}` and :math:`T_e=T_i=15\,\mathrm{eV}`,
the script plots electron densities, effective potentials, :math:`g_{ii}(r)`
and :math:`S_{ii}(k)`. Symmetric logarithmic axes show both signs of
:math:`V_{ii}` and :math:`V_{ei}` in real and reciprocal space.

Edit **User input** to change the state or output. Set solver options in
``over_write`` and average-atom options in ``over_write["aa_overrides"]``.
See :doc:`user_guide/quantum_defaults`.

The density-of-states (DOS) figure shows bound energies and continuum states
inside the Wigner–Seitz sphere. ``SAVE_FIGURES = True`` saves it as
``outputs/single_species_dos.png`` and ``outputs/single_species_dos.pdf``.
With ``SAVE_NPZ = True``, read the continuum DOS from the saved state:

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

Mixtures
--------

In ``CH1.36``, there are 1.36 H atoms per C atom. Use ``[0, 1]`` for the C–H pair.

.. code-block:: python

   import otter

   mixture = otter.Plasma(formula="CH1.36", rho_g_cc=8.1, Te_ev=15.0, Ti_ev=15.0)
   ch = mixture.solve()
   g_ch = ch["ion"]["gij_r"][0, 1]

An omitted count means one. Alternatively, supply ``elements`` with
``counts`` or ``number_fraction`` and omit ``formula``.

The :download:`mixture example <../../examples/mixture_workflow.py>` uses
Thomas–Fermi electrons for C₁₀H₈O₄ at 1.3 g/cm³ and 100 kK. It plots
all six distinct ion pairs. Otter defaults to quantum electrons with
Dirac exchange.

.. code-block:: console

   $ poetry run python examples/mixture_workflow.py

Edit ``FORMULA`` to change the composition. For a two-species calculation,
see the :doc:`CH1.36 gallery example <gen_examples/plot_ch136_mixture_workflow>`.

Runtime output
--------------

The report includes the state, Wigner--Seitz radius, SCF changes ``d_n``
and ``d_v``, chemical potential, bound levels and elapsed time.
Pass ``show_progress=False`` for a quiet run or ``debug=True`` for charge,
continuum, tail-matching, mixer and timing diagnostics.

The adaptive quantum SCF summary lists detected resonances after the
bound levels. Each row gives the angular momentum channel and the peak
energy and full width at half maximum (FWHM) in the Wigner--Seitz partial
DOS. Both energies are in Ha.
An unresolved position or width is printed as ``unresolved``. When the quantum
solve supplies no peak data, the summary prints ``unavailable``.
See the :doc:`iron DOS and resonance <gen_examples/plot_iron_resonance_dos>`
and the :doc:`occupied carbon peak <benchmarks/gen_benchmarks/plot_carbon_resonance_dos>`.

Reuse an electronic state
-------------------------

For a mixture at fixed density and electron temperature, reuse the
electronic solution and the QOZ channels when changing the ion temperature:

.. code-block:: python

   from dataclasses import replace

   import otter

   plasma = otter.Plasma(formula="CH1.36", rho_g_cc=8.1, Te_ev=15.0)
   electronic = plasma.solve()["electronic"]
   qoz = plasma.prepare_qoz(electronic)
   for Ti_ev in (15.0, 10.0):
       state = replace(plasma, Ti_ev=Ti_ev)
       ions = state.solve_from_electronic(electronic, preparation=qoz)["ion"]
       print(Ti_ev, ions["hnc_converged"])

With no ``Ti_ev``, ``plasma.solve_from_electronic(electronic)`` rebuilds
the electronic result without solving HNC. Omit ``preparation`` in that case.

Assess charge closure, SCF convergence, HNC residuals and model applicability
before using the results. See :doc:`benchmarks/index` for validation cases.

Consistent PNG and PDF figures
------------------------------

Plot the first species pair from the initial calculation and save both formats:

.. code-block:: python

   import matplotlib.pyplot as plt
   from otter.plotting import save_figure, set_style

   set_style("thesis", palette="bing")
   fig, ax = plt.subplots()
   ax.plot(k, s_ii)
   ax.set(xlabel=r"$k$ [Bohr$^{-1}$]", ylabel=r"$S_{ii}(k)$")

   paths = save_figure(fig, "outputs/sii")
   print(paths["png"], paths["pdf"])
   plt.show()

Optional closure for a pure element
-----------------------------------

Select the Rosenfeld--Ashcroft closure for a strongly coupled ion fluid:

.. code-block:: python

   import otter

   plasma = otter.Plasma(
       formula="Al",
       rho_g_cc=8.1,
       Te_ev=5.0,
       Ti_ev=5.0,
       hnc_bridge_model="rosenfeld_ashcroft",
   )
   result = plasma.solve()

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

Google Colab
------------

The notebook uses Otter 0.4.6 to calculate aluminium orbitals, electron
density, the density of states, pair potentials and ion correlations at
8.1 g/cm³ and :math:`T_e=T_i=1` eV. See the
:doc:`aluminium example <gen_examples/plot_al_full_workflow>` for the same state.

.. raw:: html

   <p><a href="https://colab.research.google.com/github/otter-hed/otter/blob/main/notebooks/00-otter_intro.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></p>
