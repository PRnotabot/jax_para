# ParaBlade MPhys Integration Module
"""
OpenMDAO and MPhys wrappers for ParaBlade blade geometry parametrization.

This module provides components for coupling ParaBlade with CFD codes
(SU2, DAFoam/OpenFOAM, etc.) via the MPhys framework.

Classes
-------
ParaBladeBuilder
    MPhys Builder for ParaBlade geometry.
ParaBladeGeometry
    OpenMDAO component computing blade surface coordinates.
ParaBladeMeshCoords
    Component outputting initial surface mesh coordinates.
"""

# Lazy imports to allow module usage without OpenMDAO for utilities
def __getattr__(name):
    if name == 'ParaBladeBuilder':
        from .builder import ParaBladeBuilder
        return ParaBladeBuilder
    elif name == 'ParaBladeGeometry':
        from .geometry import ParaBladeGeometry
        return ParaBladeGeometry
    elif name == 'ParaBladeMeshCoords':
        from .geometry import ParaBladeMeshCoords
        return ParaBladeMeshCoords
    elif name == 'CamberlineComponent':
        from .geometry import CamberlineComponent
        return CamberlineComponent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    'ParaBladeBuilder',
    'ParaBladeGeometry',
    'ParaBladeMeshCoords',
    'CamberlineComponent',
]

