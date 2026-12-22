Carbon ionization and electronic structure versus density
==========================================================

The full average-atom calculation for carbon at 100 eV spans 84 densities
from 0.1 to 450 g/cm³.

.. include:: /_static/gallery_results/plot_carbon_ionization_levels/results.rst

The script calls ``solve_full_only`` once per density and reads the levels
and continuum DOS from that same average atom.
