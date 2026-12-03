Short regular-origin continuum start
====================================

``FullExternalConfig(cont_origin_points=16)`` selects a short regular series
for the continuum wave before ordinary Numerov propagation. Zero retains
the two-point cusp initializer. The same setting applies to full and external
states, with nuclear charges :math:`Z` and zero, respectively. Bound-state
search and normalization are unchanged.


.. warning::

   This option is not qualified as a default SCF replacement. Analytic origin
   controls pass, but a complete Fe state changes its endpoint and increases
   its finite PA residual. Keep the two-point default for production inputs.

Regular solution
----------------

In atomic units the radial equation is (:cite:`StarrettSaumon2014`, Eq. A4)

.. math::

   u_\ell''(r)=\left[\frac{\ell(\ell+1)}{r^2}
                       +2\{V(r)-E\}\right]u_\ell(r).

Write :math:`V(r)=-Z/r+\sum_{j\geq0}v_jr^j` and
:math:`u_\ell(r)=r^{\ell+1}\sum_{n\geq0}a_nr^n`.
Equating powers gives the Frobenius recurrence

.. math::

   n(n+2\ell+1)a_n
   =-2Za_{n-1}
      +2\sum_{j=0}^{n-2}(v_j-E\delta_{j0})a_{n-2-j},
   \qquad a_0=1.

In particular :math:`a_1=-Z/(\ell+1)` preserves the nuclear cusp.
This recurrence is derived directly from the cited radial equation; it is
not an additional plasma model or a modification of the Numerov operator.
The two-point cusp formula retains only this leading behavior. Extending the
regular representation over a short interval avoids feeding its starting
error into the subsequent outward recurrence.

Implementation
--------------

The known Coulomb singularity is removed before fitting a degree-six
polynomial to the regular potential inside 0.03 Bohr. A forty-term series
supplies the first sixteen grid samples. Expressing its arbitrary amplitude
at the joining radius prevents high-angular-momentum starting values from
all underflowing. Scattering matching subsequently fixes the physical
normalization; no electron-density rescaling is performed.

Only these first samples change. The radial grid, ordinary Numerov recurrence,
angular selection, matching window, energy quadrature, B3 representation and
SCF stopping criteria retain their configured values. An insufficient origin
fit interval raises an error. Direct scattering calls require both
``origin_points=16`` and the known ``nuclear_charge``. Energy caches and retained
full-state inputs must use the same origin setting.

Scope
-----

The short series reduces origin initialization error. It does not remove
the global fourth-order error of ordinary Numerov propagation or certify
continuum energy integration, weak bound states or the density tail.
After SCF, compare WS occupation, separate full/external source charges,
finite-radius PA charge and potential residuals. Passing one of these
checks does not establish the others.
