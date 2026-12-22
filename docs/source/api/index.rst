API reference
=============

Stable high-level interface
---------------------------

Pass all inputs to :class:`otter.Plasma` by keyword, then call
:meth:`~otter.Plasma.solve`. Use ``formula`` for ``Al``, ``CH2`` or ``CH1.36``.
See :doc:`../quickstart` for units and examples.

.. currentmodule:: otter

.. autosummary::
   :toctree: ../_autosummary

   Plasma
   parse_formula_composition
   resolve_plasma_composition
   StateExportOptions
   save_plasma_state
   load_plasma_state
   bound_wavefunctions
   ion_orbital_form_factors
   rayleigh_weight

.. autofunction:: otter.io.save_npz_atomic

Pass ``result["electronic"]`` to :meth:`Plasma.solve_from_electronic` to
reuse an electronic state. For a mixture, :meth:`Plasma.prepare_qoz` takes
the same input and prepares the QOZ channels once for an ion temperature scan.

.. autosummary::
   :toctree: ../_autosummary

   PreparedQOZ

Plasma results and state files
------------------------------

:doc:`Plasma results and portable NPZ files <../user_guide/state_exports>`
lists field names, units, array dimensions and species indices. It shows how
to read electron densities, form factors, pair potentials and correlation
functions from a plasma result or a saved state.

The stable state-file interface offers selective electronic-summary,
electronic-level, ion-structure, and complete profiles.  The complete profile
stores native average-atom fields, :math:`q(k)`, :math:`f(k)`, electron
response and LFC, interaction channels, :math:`V_{ab}`, :math:`g_{ab}`, and
:math:`S_{ab}` without pickled Python objects.

.. currentmodule:: otter.io.state

.. autosummary::
   :toctree: ../_autosummary

   build_state_arrays
   validate_state_arrays

Average-atom configuration
--------------------------

Use the :doc:`quantum defaults and overrides <../user_guide/quantum_defaults>`
for parameter names, units and the resolved defaults of the full and external solves.

.. currentmodule:: otter.electronic

.. autosummary::
   :toctree: ../_autosummary
   :template: autosummary/aa_config.rst

   FullExternalConfig

Parameter-grid calculations
---------------------------

Install the optional HDF5 dependency with ``poetry install -E grid``.
See :doc:`../user_guide/parameter_grids` for the file layout and examples.

.. currentmodule:: otter.grid

.. autosummary::
   :toctree: ../_autosummary

   GridConfig
   run_grid

Scientific plotting
-------------------

Use :func:`otter.plotting.style_context` to apply the figure style and
:func:`otter.plotting.save_figure` to save a 300 dpi PNG and a vector PDF.

.. currentmodule:: otter.plotting

.. autosummary::
   :toctree: ../_autosummary

   set_style
   style_context
   style_rcparams
   grid_figsize
   add_panel_label
   save_figure

.. py:data:: PALETTES

   Named colour sequences accepted by the plotting style.

.. py:data:: FIGURE_SIZES

   Named figure dimensions in inches.

.. _internal-modules:

Model and diagnostic tools
--------------------------

Use ``otter.electronic`` and ``otter.ionic`` for individual model calculations,
``otter.numerics`` for numerical operations and ``otter.io`` for file access.

API stability
-------------

For scripts that you plan to reuse, choose the functions listed here and
the :doc:`documented result fields <../user_guide/state_exports>`.
Undocumented fields and :doc:`experimental models <../experimental/index>`
may change between versions.
