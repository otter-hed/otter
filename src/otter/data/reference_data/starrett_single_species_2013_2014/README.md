# Starrett–Saumon single-species reference curves

The carbon curve at 12.64 g/cm³ and 64.64 eV corresponds to Fig. 8 of
[Starrett and Saumon (2013)](https://doi.org/10.1103/PhysRevE.87.013104).
Its QTCP and TFTCP curves nearly coincide. Figure 5 gives iron at
22.5 g/cm³ and 10 eV in the same reduced radial coordinate as the CSV.
The [erratum](https://doi.org/10.1103/PhysRevE.88.059901) corrects the
TF-MD comparison points in the upper panels.

Hydrogen and tungsten appear in Fig. 2 of
[Starrett and Saumon (2014)](https://doi.org/10.1016/j.hedp.2013.12.001).
The per-file records give the corresponding figure, radial unit and
uncertainty in the digitized line.

Column 2 is the dimensionless ion pair distribution \(g_{ii}(r)\).
The first-column unit is recorded per file in `manifest.json`; conversion to
\(r/R_{\rm WS}\) is performed only while plotting. Small negative values are
retained as extraction noise. The local files do not encode an unambiguous
method label for every curve, so none is invented.

The source publication and its PDF are not bundled.  The maintainer has
explicitly chosen to publish the numerical extractions with source
attribution and license status `NOASSERTION`; they are not covered by
Otter's BSD-3-Clause software license.  This repository policy does not
assert a publisher- or author-supplied data license.  See `manifest.json` and
the parent reference-data notice before reuse.
