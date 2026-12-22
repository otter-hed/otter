Citing Otter
============

If you use Otter in a scientific publication, please cite Chongbing Qu,
Julian Lütgert, and Dominik Kraus, *Otter*, version 0.4.6, computer software (2026),
https://github.com/otter-hed/otter.

You can also use ``CITATION.cff`` or GitHub's **Cite this repository** menu.
For the papers behind each model, see the :doc:`bibliography` or download
:download:`CITATIONS.md <../../CITATIONS.md>`. These references are optional
when citing the software.

Runtime citation API
--------------------

Use :meth:`otter.Plasma.citation` to get the references for a model
without running the solver.

.. code-block:: python

   import otter

   plasma = otter.Plasma(formula="Al", rho_g_cc=8.1, Te_ev=15.0, Ti_ev=15.0)
   print(plasma.citation())                # readable references
   print(plasma.citation(style="bibtex"))  # BibTeX entries
   print(plasma.citation(style="cite"))    # LaTeX citation

The keys are available as ``plasma.citation_keys``. Electronic and ionic
configuration objects also provide this API. References come from the
packaged ``otter/literature.bib`` file. The ``otter.literature`` module also
provides ``bibliography_entries`` and the three formatting helpers for
applications that need to build their own reports.

For quantum calculations with B3 enabled, the configuration includes the
thermal pole of :cite:t:`PironBlenski2011`, Eqs. (39)–(41). TF initialization
and Eyert mixing cite :cite:t:`Eyert1996` and the average-atom update of
:cite:t:`StarrettEtAl2019`, Eqs. (59)–(63). A mixture collects the references
for the settings of each species. Supplying an ion temperature adds the
selected QOZ and ionic-closure references. The static finite-temperature
Lindhard integral follows :cite:t:`Chabrier1990`, Eq. (13).

.. autoclass:: otter.literature.CitationMixin
   :members: citation

.. autofunction:: otter.literature.bibliography_entries

.. autofunction:: otter.literature.write_citations_markdown

Reference rules for contributors
--------------------------------

* Add a stable key, authors, year, and DOI to ``src/otter/literature.bib``
  before introducing a new literature reference.
* Put ``:cite:p:`` or ``:cite:t:`` beside equations and model descriptions in
  RST, and add a ``References`` section with the canonical key to Python
  docstrings.
* Expose the selected keys through ``citation_keys`` for every selectable
  model. Test ``plain``, ``bibtex``, and ``cite`` output.
* Identify Otter-specific discretization, regularization, and convergence
  choices separately; a paper describing a physical model does not validate
  every numerical implementation detail.

The :doc:`bibliography` uses the same BibTeX file.
