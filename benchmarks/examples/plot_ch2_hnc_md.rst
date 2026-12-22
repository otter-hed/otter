CH₂: HNC and molecular dynamics
================================

.. raw:: html

   <video controls loop muted playsinline preload="metadata"
          poster="../../_static/benchmarks/ch2_hnc_md/ch2_md.png"
          style="display:block; width:min(100%,760px); margin:0 auto;">
     <source src="../../_static/benchmarks/ch2_hnc_md/ch2_md.mp4"
             type="video/mp4">
     Your browser does not support embedded MP4 video.
   </video>

.. only:: not html

   .. image:: /_static/benchmarks/ch2_hnc_md/ch2_md.png
      :alt: Illustrative OVITO rendering of a 3072-ion CH₂ trajectory

The material is polypropylene (PP), represented by a carbon–hydrogen
mixture with a 1:2 atomic ratio at :math:`0.946\ \mathrm{g\,cm^{-3}}`.
The animation shows a recorded molecular dynamics (MD) trajectory of
3,072 ions. The benchmark compares pair distributions :math:`g_{ab}(r)`
and partial structure factors :math:`S_{ab}(k)` for C–C, C–H and H–H.

For each electron temperature (9, 29 or 99 eV), Otter solves the
carbon and hydrogen average atoms at a common chemical potential. At fixed
:math:`T_e`, the same effective pair potentials are used for all three
ratios :math:`T_i/T_e=0.2,0.5,1`.

Otter uses the quantum Ornstein–Zernike (QOZ) pair potentials of
:cite:t:`StarrettEtAl2014` (p. 033110-3, Eq. 20). The hypernetted-chain
(HNC) approximation sets the bridge function :math:`B_{ab}(r)=0` in
Eq. (18) of that paper (see also p. 033110-5, Sec. VII). The paper
assumes thermal equilibrium. For :math:`T_i\ne T_e`, Otter keeps the
electronic screening at :math:`T_e` and evaluates the ionic correlations
at :math:`T_i`.

Recorded results
----------------

.. include:: /_static/gallery_results/plot_ch2_hnc_md/results.rst

Recorded MD protocol
--------------------

LAMMPS :cite:p:`ThompsonEtAl2022` evolved 1,024 C and 2,048 H ions in a
periodic cube of side length 29.322944 Å (55.4123 Bohr). The pair
cutoff was 48% of the box length :math:`L`. Each run used eight MPI ranks with one thread
per rank and a 0.01 fs timestep. Thermostatted equilibration (NVT) lasted
13,330 steps (133.30 fs). Production at constant energy (NVE) lasted
133,302 steps (1,333.02 fs). The target :math:`T_i` sets the thermostat
temperature. The table gives the measured mean after thermostat removal.

The MD tables use the QOZ-derived potentials. Three states require extra
short-range treatment.

* At :math:`T_e=99` eV and :math:`T_i=49.5` or 99 eV, the MD potential
  uses the analytic Coulomb core below 0.3 Bohr and blends into the QOZ
  potential by 0.5 Bohr.
* At :math:`T_e=T_i=29` eV, the H–H table extends to 0.01 Bohr. A quadratic
  continuation of the screened part matches its value and force at
  0.1 Bohr. LAMMPS adds the Coulomb term analytically.

HNC uses the original QOZ potentials. The differences also reflect finite
cell size, sampling and time integration, so they cannot isolate the
contribution of bridge correlations.

Two estimates of the partial structure factors
-----------------------------------------------

The RDF-transform and density-mode estimates use the same trajectory.
For each species :math:`a` with
:math:`N_a` ions, Otter computes the density mode at each nonzero periodic
wavevector :math:`\mathbf{k}=2\pi\mathbf{n}/L`. The density-mode estimate
uses the normalization of :cite:t:`AshcroftLangreth1967` (Sec. II, p. 686).

.. math::

   \rho_a(\mathbf{k},t) = \sum_{j\in a} e^{i\mathbf{k}\cdot\mathbf{r}_j(t)},
   \qquad
   S_{ab}(k) =
   \frac{\left\langle\operatorname{Re}[\rho_a(\mathbf{k},t)
   \rho_b^*(\mathbf{k},t)]\right\rangle}{\sqrt{N_aN_b}}.

Otter counts one vector from each :math:`\pm\mathbf{k}` pair, averages
within each radial bin and then averages over 21 frames saved every
6,665 steps, starting at step zero of production.

Separating the self term :math:`\delta_{ab}` from distinct pairs gives
the equivalent radial distribution function (RDF) expression in the
homogeneous limit, with :math:`n_a=N_a/L^3`
(:cite:t:`StarrettEtAl2014`, p. 033110-2, Eq. 10).

.. math::

   S_{ab}^{g}(k) = \delta_{ab} +
   \sqrt{n_a n_b}\,\mathcal{F}[g_{ab}(r)-1](k).

LAMMPS sampled the RDF every 133 steps in 20 blocks of 50 samples.
For each block, Otter linearly interpolates :math:`g_{ab}-1` from bin
centres to :math:`r_i=i\Delta r`, sets it to zero beyond the last centre
and applies the strict DST-I radial transform.

The shaded bands show twice the standard error of the mean on each side.
Otter divides the sample standard deviation by :math:`\sqrt{21}` for
density modes and by :math:`\sqrt{20}` for RDF blocks. These bands omit
time correlations and systematic errors from the finite radial cutoff.

Running the benchmark
---------------------

At each electron temperature, :meth:`otter.Plasma.prepare_qoz` uses
``result["electronic"]`` once. The script reuses the pair potentials
for every ratio in ``TI_OVER_TE``.

The runner performs all nine MD simulations by default and requires
:doc:`LAMMPS and MPI </user_guide/lammps_md>`. Set ``OTTER_CH2_RUN_MD=0``
to compute only the electronic states and HNC results. The ``MD_SETTINGS``
block sets the timestep, run lengths and MPI rank count.
