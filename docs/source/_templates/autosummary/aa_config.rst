{{ fullname | escape | underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}(element, temperature_ev, rho_g_cc, ...)
   :class-doc-from: class

Input parameters
----------------

The table gives the constructor defaults. See :doc:`/user_guide/quantum_defaults`
for the values resolved from the model and geometry at run time.

.. list-table::
   :header-rows: 1

   * - Parameter
     - Type
     - Default
{% for name, annotation, default in aa_parameters %}
   * - ``{{ name }}``
     - ``{{ annotation }}``
     - {% if default is none %}Required{% else %}``{{ default }}``{% endif %}
{% endfor %}
