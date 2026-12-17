Short regular-origin continuum start
====================================

The default continuum start uses the first-order Coulomb cusp.
``FullExternalConfig(cont_origin_points=16)`` selects a longer regular
series. The same setting applies to full and external states, with
nuclear charges :math:`Z` and zero, respectively.


.. warning::

   The short series is experimental. In the Fe test it increased the
   finite-radius pseudoatom charge error. Check the converged density
   and charge for the state of interest.

Regular solution
----------------

Here :math:`u_\ell(r)=rR_\ell(r)` denotes the reduced radial orbital
called :math:`P` in the :doc:`Al guide </user_guide/al_full_workflow>`.
The radial equation in atomic units is
(:cite:t:`StarrettSaumon2014`, p. 40, Eq. A4)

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
This recurrence follows by substituting the power series into Eq. A4.
The default start holds the logarithmic slope of
:math:`u_\ell/r^{\ell+1}` constant over samples 0 through 3. Thus
:math:`u_\ell \propto r^{\ell+1}\exp[-Zr/(\ell+1)]` reproduces the linear
term. Otter starts the first centered Numerov stencil at index 3, as in
the bound solver. This avoids applying the stencil at the two interior
points closest to the singularity in the transformed equation. The inner
interval must still resolve the nuclear scale.

Implementation
--------------

For the optional series, Otter removes the nuclear pole and fits a degree-six
polynomial to the regular potential inside 0.03 Bohr. A forty-term series
supplies the first sixteen grid samples. Expressing its arbitrary amplitude
at the joining radius prevents high-angular-momentum starting values from
all underflowing. Scattering matching subsequently fixes the physical
normalization; no electron-density rescaling is performed.

Only these first samples change. The radial grid, ordinary Numerov recurrence,
angular selection, matching window, energy quadrature, B3 representation and
SCF stopping criteria retain their configured values. An insufficient origin
fit interval raises an error. Direct scattering calls require both
``origin_points=16`` and the known ``nuclear_charge`` for the series.
With the default start, a direct call that omits the charge estimates it
by extrapolating :math:`-r V(r)` linearly to zero. An energy cache requires
the same origin setting and nuclear charge throughout.

Scope
-----

The short series reduces origin initialization error. It does not remove
the global fourth-order error of ordinary Numerov propagation or certify
continuum energy integration, weak bound states or the density tail.
After SCF, compare WS occupation, separate full/external source charges,
finite-radius PA charge and potential residuals. Passing one of these
checks does not establish the others.
