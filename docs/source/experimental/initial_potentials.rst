TF initial potentials
=====================

``initial_potential="tf"`` prepares an initial potential with the existing
Thomas--Fermi solver before starting the quantum full/external workflow:

.. code-block:: python

   from otter.electronic import FullExternalConfig, solve_full_then_external

   config = FullExternalConfig("C", 40.0, 20.0)
   result = solve_full_then_external(config)
   print(result["initialization"])

The TF calculation uses the same material, XC model, ion background and
imposed potential corrections. For PBE exchange and correlation, the TF
initializer evaluates the requested Libxc functionals at each local density
with zero density gradient. In this limit the correlation gradient correction
vanishes and the exchange enhancement factor is one
(:cite:t:`PerdewBurkeErnzerhof1996`, Eqs. (7) and (14)).
Otter uses this limit to initialize the potential. The quantum solver uses
the complete radial PBE potential from its first iteration. A standalone
``electronic_model="tf"`` calculation uses the requested XC model in full.

The resulting starting potential is mapped onto the quantum grid
through the existing initial-potential interface. Bound levels, quantum
densities and neutrality are recomputed by the quantum solver. Both quantum
SCF stages and their stopping tolerances remain unchanged.

``v_full_init`` supplies a starting potential for a fresh full SCF, including
across temperatures or XC models. To skip the full solve, ``full_result_init``
requires an accepted state at the same temperature, XC, geometry and full
potential inputs. A neutral calculation can reuse only a full state recorded
as neutral. To start from a fixed-chemical-potential state, pass its
``v_full`` as ``v_full_init`` and its ``r`` as ``v_full_init_r``. The new full
SCF solves for the neutral chemical potential.
External-only settings can be changed independently. A supplied
``v_ext_init`` seeds the external TF calculation when TF preparation runs.
The separate quantum external SCF follows ``ext_initial_potential``. The
full-only workflow prepares only its requested branch. TF preparation
failures raise an error.

``result["initialization"]`` records the source and preparation time. Total
runtime includes TF preparation and any existing quantum recovery. The initial
source is also retained in saved metadata after a recovery calculation.

The default full quantum calculation uses the screened TF potential and five
coarse quantum iterations. Set ``initial_potential="coulomb"`` to start from
the bare nuclear potential. The separate external quantum SCF starts from
zero potential at the final full-system chemical potential and background
density. To start this external SCF from its screened TF potential, set
``ext_initial_potential="tf"``:

.. code-block:: python

   config = FullExternalConfig("Fe", 100.0, 1.0, ext_initial_potential="tf")
   result = solve_full_then_external(config)
   print(result["ext_status"]["initial_potential"])  # tf

The default is ``ext_initial_potential="zero"``. With the TF option, both
quantum branches can use potentials from one TF calculation. If the full
branch starts from a Coulomb potential, a supplied potential or a retained
full result, the solver prepares the external TF potential separately.
The external quantum SCF starts directly on the mapped potential and
recomputes its density at the final full-system chemical potential. Saved
metadata records the chosen source in ``meta["ext_initial_potential"]``.

For controlled full-system startup comparisons, set ``stage1_max_iter``
to an integer from one to five. To enter the main SCF directly from the TF
potential while retaining its usual mixer settings, use:

.. code-block:: python

   config = FullExternalConfig(
       "C", 1.0, 1.0,
       stage1_max_iter=0,
       continuation_stage2_from_init=True,
       continuation_scf_mixing_scheme=None,
       continuation_scf_mixing_m=None,
       continuation_scf_mix=None,
   )

The main SCF still determines its energy cutoff from the configured policy.
Different startup paths can produce different realized cutoffs even with
identical input settings.

In a 32-state H, Be, C, Al and Fe comparison, both quantum branches
converged from every TF start without a free-wave substitution. The Coulomb
start completed 31 states, including eight recoveries from a TF seed. Finite
SCF tolerances and adaptive energy ceilings can leave different endpoint
densities and charges; these diagnostics remain relevant for either start.
