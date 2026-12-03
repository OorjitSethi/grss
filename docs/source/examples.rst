Examples
========

Gauss initial orbit determination and fitting
-------------------------------------------

The `Gauss IOD benchmark <https://github.com/OorjitSethi/grss/tree/main/examples/gauss_iod>`_
initializes four asteroid orbits from three directions, fits additional
observations with GRSS, and compares held-out predictions with JPL Horizons.
It includes cached reference vectors, Matplotlib figures, and a comparison of
31-day and 61-day fitting arcs. The inputs are noise-free geometric directions,
so these are controlled recovery tests rather than telescope-data validation.

.. nbgallery::
   :caption: Orbit Propagation Examples:

   tests/python/prop/apophis.ipynb
   tests/python/prop/didymos.ipynb
   tests/python/prop/icarus.ipynb
   tests/python/prop/moshup.ipynb

.. nbgallery::
   :caption: Orbit Determination Examples:

   tests/python/fit/chesley.ipynb
   tests/python/fit/eggl.ipynb
   tests/python/fit/farnocchia.ipynb
   tests/python/fit/shantanunaidu.ipynb
