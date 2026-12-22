The iron l = 2 resonance and the continuum DOS
==============================================

For iron at 1 eV and 8 g/cm³, the calculated :math:`l=2` continuum density
of states peaks at 0.3602 Ha above threshold. The centrifugal barrier
partially confines the electron in the inner well, and the scattering
phase rises rapidly near the peak.

.. include:: /_static/gallery_results/plot_iron_resonance_dos/results.rst

The NPZ in ``benchmarks/outputs/iron_resonance_dos/dos/`` contains the plotted
spectra and phases. See :ref:`resonance-spectrum-npz` for the array names.
The :doc:`carbon benchmark </benchmarks/gen_benchmarks/plot_carbon_resonance_dos>`
checks the occupied area of a narrower resonance.

The script passes ``FullExternalConfig`` to ``solve_resonance_spectrum``
to obtain the energy grid, DOS and resonance data.
