API reference
=============

Stable high-level interface
---------------------------

Use the workflow functions below to calculate electronic and ionic structure.

.. currentmodule:: otter

.. autosummary::
   :toctree: ../_autosummary

   PlasmaWorkflowConfig
   solve_plasma_workflow
   continue_plasma_workflow_from_electronic_result
   run_formula_workflow
   parse_formula_composition
   resolve_plasma_composition
   StateExportOptions
   save_plasma_state
   load_plasma_state
   bound_wavefunctions
   ion_orbital_form_factors
   rayleigh_weight

.. autofunction:: otter.io.save_npz_atomic

For repeated ion-temperature calculations on one mixture electronic state:

.. currentmodule:: otter.workflows

.. autosummary::
   :toctree: ../_autosummary

   PreparedMulticomponentIonStructure
   prepare_multicomponent_ion_structure_from_electronic_result

Workflow results and state files
--------------------------------

:doc:`Workflow results and portable NPZ files <../user_guide/state_exports>`
lists field names, units, array dimensions and species indices. It shows how
to read electron densities, form factors, pair potentials and correlation
functions from a workflow result or a saved state.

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

Internal modules
----------------

The ``otter.electronic``, ``otter.ionic``, ``otter.numerics``, and
``otter.io`` packages contain lower-level model and diagnostic APIs.  They are
documented progressively as their contracts stabilize.  Code outside Otter
should not rely on private names or dictionary fields that are absent from the
public result schema.

Experimental APIs are documented separately under
:doc:`../experimental/index`; their presence does not imply the stability
guarantees of this page.

API stability
-------------

Public additions require:

* a NumPy-style docstring with units and array shapes;
* a literature reference for physical models;
* validation of accepted values and failure modes;
* at least one focused test;
* an example when the behavior is not evident from the signature.
