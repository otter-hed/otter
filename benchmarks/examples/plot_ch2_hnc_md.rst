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

The animation illustrates the ion distribution and is not used in the
quantitative comparisons.

The material is polypropylene (PP), represented by its reduced C:H composition,
CH₂, at :math:`\rho=0.946` g cm\ :sup:`-3`. This comparison uses
:math:`T_e=9,29,99` eV and :math:`T_i/T_e=0.2,0.5,1.0`: six states with unequal electron and ion
temperatures and three equilibrium states. At each electron temperature, one
converged IS electronic state supplies the QOZ-derived pair potential for all three ion
temperatures. AA uses its default radial resolution and convergence controls.

HNC sets the bridge function to zero, :math:`B_{ab}(r)=0`. LAMMPS MD
:cite:p:`ThompsonEtAl2022` samples the classical many-ion distribution without
that closure. Differences can include bridge correlations, finite cell size,
potential tabulation, integration error and sampling uncertainty. For the two
hottest MD states, the known Coulomb core is restored below 0.3 Bohr and
blended back to the native QOZ potential by 0.5 Bohr. HNC retains the native
QOZ potential; the comparison therefore also includes this numerical core
treatment. Otter implements VMHNC only for single-species systems.

At :math:`T_e=T_i=29` eV, H–H encounters can reach below 0.1 Bohr.
The MD table extends to 0.01 Bohr for this pair. A quadratic continuation
of the screened remainder matches its value and force at 0.1 Bohr;
LAMMPS adds the Coulomb repulsion analytically.

MD protocol
-----------

Each state contains 1024 C and 2048 H ions. The fixed timestep is 0.01 fs.
NVT equilibration and NVE production last :math:`50\,\omega_p^{-1}` and
:math:`500\,\omega_p^{-1}`, respectively; step counts follow from those
physical durations. NVE energy drift is checked before accepting a trajectory.
The labelled ion temperatures are NVT targets. Actual NVE mean temperatures
are saved in the MD results and can differ after removal of the thermostat.
The cubic cell has a side length of 29.322944 Å (55.4123 Bohr) and a potential
cutoff of :math:`0.48L`, below the minimum-image limit :math:`L/2`.

Each trajectory used eight MPI ranks on eight efficiency cores, with one
thread per rank. Each state supplies 20 RDF blocks and 21 production frames.
HNC times exclude electronic and QOZ preparation. MD times include LAMMPS,
RDF analysis and direct structure-factor evaluation.

How the MD structure factors are estimated
------------------------------------------

The MD :math:`S_{ab}(k)` is evaluated directly from the saved NVE trajectory,
not by Fourier transforming the finite-range :math:`g_{ab}(r)`.  For every
saved frame :math:`t` and nonzero periodic wavevector
:math:`\mathbf{k}=2\pi\mathbf{n}/L`, the species density mode is

.. math::

   \rho_a(\mathbf{k},t)=\sum_{j\in a}
   \exp\!\left[i\mathbf{k}\cdot\mathbf{r}_j(t)\right].

The Ashcroft--Langreth partial structure factor is estimated as

.. math::

   S_{ab}(k)=\left\langle
   \frac{\operatorname{Re}\!\left[
   \rho_a(\mathbf{k},t)\rho_b^*(\mathbf{k},t)\right]}
   {\sqrt{N_aN_b}}
   \right\rangle_{t,\,|\mathbf{k}|\ \mathrm{bin}} .

Thus all independent periodic vectors in the same radial :math:`k` bin are
averaged in each frame, followed by an average over the 21 saved production
frames.  The shaded band is :math:`\pm2\,\mathrm{SEM}_{\rm frame}`, where the
reported frame SEM is the standard deviation of the per-frame shell averages
divided by :math:`\sqrt{21}`.  It does not apply an autocorrelation-time
correction, so it should be read as a sampling diagnostic rather than a
rigorous confidence interval.  Only radial bins containing at least 12
periodic wavevectors are plotted; the omitted smallest-:math:`k` bins are the
most direction-starved in the finite simulation cell.

As an independent estimator, every one of the 20 LAMMPS RDF blocks is also
transformed using Otter's strict DST-I radial transform,

.. math::

   S_{ab}^{g}(k)=\delta_{ab}
   +\sqrt{n_an_b}\,\mathcal{F}\!\left[g_{ab}(r)-1\right].

Each RDF block averages 50 production samples, so this estimator uses 1000
RDF samples rather than the 21 saved coordinate frames used by the direct
density modes.  LAMMPS reports :math:`g_{ab}` at radial-bin centres; the
corresponding :math:`h_{ab}=g_{ab}-1` is linearly interpolated to the strict
:math:`r_i=i\,\Delta r` lattice and closed to zero at the first DST point
beyond the final RDF centre.  Its shaded band is :math:`\pm2` SEM across the
20 independently transformed RDF blocks.

The recorded results compare RDF-transform and density-mode structure factors. Their
sampling bands omit autocorrelation and finite-range systematic errors; a
smaller band alone does not establish a more accurate estimator.

Recorded results
----------------

.. include:: /_static/gallery_results/plot_ch2_hnc_md/results.rst

The nine MD trajectories require LAMMPS and MPI. The runner’s ``MD_SETTINGS``
block sets the timestep and MPI rank count.
