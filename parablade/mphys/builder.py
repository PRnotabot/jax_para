"""
MPhys Builder for ParaBlade blade geometry.

This module provides the Builder interface for integrating ParaBlade
with MPhys scenarios.
"""

import copy
import numpy as np
from typing import Dict, List, Optional, Any, TYPE_CHECKING

try:
    from mphys.builder import Builder
except ImportError:
    # Fallback base class if mphys not installed
    class Builder:
        """Stub Builder class when mphys is not available."""
        def __init__(self):
            pass

from .utils import get_dv_info_from_config, get_dv_names_for_parametrization

if TYPE_CHECKING:
    from mpi4py import MPI


class ParaBladeBuilder(Builder):
    """
    MPhys Builder for ParaBlade blade geometry parametrization.

    This builder provides components for coupling ParaBlade's blade
    geometry with CFD solvers through MPhys scenarios.

    Parameters
    ----------
    config_file : str, optional
        Path to ParaBlade configuration file (.cfg)
    config_dict : dict, optional
        Configuration dictionary (alternative to file)
    n_u : int, optional
        Number of points in u-direction (around blade), default 500
    n_v : int, optional
        Number of points in v-direction (spanwise, 3D only), default 25
    active_dvs : list of str, optional
        List of design variable names to expose. If None, all DVs are active.

    Examples
    --------
    >>> from parablade.mphys import ParaBladeBuilder
    >>> builder = ParaBladeBuilder(config_file='blade.cfg')
    >>> builder.initialize(comm)
    >>> n_nodes = builder.get_number_of_nodes()
    """

    def __init__(
        self,
        config_file: Optional[str] = None,
        config_dict: Optional[Dict[str, Any]] = None,
        n_u: int = 500,
        n_v: int = 25,
        active_dvs: Optional[List[str]] = None,
    ):
        super().__init__()

        if config_file is None and config_dict is None:
            raise ValueError("Must provide either config_file or config_dict")

        self.config_file = config_file
        self.config_dict = config_dict
        self.n_u = n_u
        self.n_v = n_v
        self.active_dvs = active_dvs

        # Will be set during initialization
        self._comm = None
        self._blade = None
        self._config = None
        self._initial_coords = None
        self._n_nodes = None
        self._ndim = None
        self._dv_info = None
        self._initialized = False

    def initialize(self, comm: "MPI.Comm") -> None:
        """
        Initialize ParaBlade with MPI communicator.

        Creates the Blade3D object and extracts initial geometry.

        Parameters
        ----------
        comm : MPI.Comm
            MPI communicator for parallel execution
        """
        if self._initialized:
            return

        self._comm = comm

        # Load configuration
        if self.config_file is not None:
            from parablade.common.config import ReadUserInput
            self._config = ReadUserInput(self.config_file)
        else:
            self._config = copy.deepcopy(self.config_dict)

        # Get dimensionality
        ndim_val = self._config.get('NDIM', [3])
        self._ndim = int(ndim_val[0]) if isinstance(ndim_val, list) else int(ndim_val)

        # Create blade object
        from parablade.blade_3D import Blade3D
        self._blade = Blade3D(self._config)

        # Initialize UV parametrization
        if self._ndim == 2:
            self._blade.initialize_uv_values(Nu=self.n_u, Nv=1)
        else:
            self._blade.initialize_uv_values(Nu=self.n_u, Nv=self.n_v)

        # Compute initial geometry
        self._blade.OPERATION_TYPE = 'GEOMETRY'
        self._blade.make_blade()

        # Extract initial coordinates
        self._initial_coords = np.real(self._blade.surface_coordinates).flatten(order='C')
        self._n_nodes = self._blade.N_points

        # Get DV info
        self._dv_info = get_dv_info_from_config(self._config)

        # Filter to active DVs if specified
        if self.active_dvs is not None:
            self._dv_info = {k: v for k, v in self._dv_info.items() if k in self.active_dvs}

        self._initialized = True

    def get_number_of_nodes(self) -> int:
        """
        Get number of surface mesh nodes.

        Returns
        -------
        int
            Total number of surface points
        """
        if not self._initialized:
            raise RuntimeError("Builder not initialized. Call initialize() first.")
        return self._n_nodes

    def get_ndof(self) -> int:
        """
        Get number of degrees of freedom per node.

        Returns
        -------
        int
            Number of DOF (2 for 2D, 3 for 3D)
        """
        if not self._initialized:
            raise RuntimeError("Builder not initialized. Call initialize() first.")
        return self._ndim

    def get_mesh_coordinate_subsystem(self, scenario_name: Optional[str] = None):
        """
        Get mesh coordinate subsystem for MPhys.

        Returns a component that outputs the initial surface coordinates.

        Parameters
        ----------
        scenario_name : str, optional
            Name of the scenario

        Returns
        -------
        ParaBladeMeshCoords
            OpenMDAO component providing initial mesh coordinates
        """
        if not self._initialized:
            raise RuntimeError("Builder not initialized. Call initialize() first.")

        from .geometry import ParaBladeMeshCoords
        return ParaBladeMeshCoords(
            initial_coords=self._initial_coords,
            ndim=self._ndim,
        )

    def get_coupling_group_subsystem(self, scenario_name: Optional[str] = None):
        """
        Get coupling group subsystem for MPhys.

        Returns the main geometry component that computes blade surface
        coordinates from design variables.

        Parameters
        ----------
        scenario_name : str, optional
            Name of the scenario

        Returns
        -------
        ParaBladeGeometry
            OpenMDAO component for geometry computation
        """
        if not self._initialized:
            raise RuntimeError("Builder not initialized. Call initialize() first.")

        from .geometry import ParaBladeGeometry
        return ParaBladeGeometry(
            blade=self._blade,
            config=self._config,
            dv_info=self._dv_info,
            initial_coords=self._initial_coords,
        )

    def get_blade(self):
        """
        Get the Blade3D instance.

        Returns
        -------
        Blade3D
            The underlying ParaBlade blade object
        """
        return self._blade

    def get_config(self) -> Dict[str, Any]:
        """
        Get the configuration dictionary.

        Returns
        -------
        dict
            Configuration dictionary
        """
        return self._config

    def get_dv_info(self) -> Dict[str, int]:
        """
        Get design variable information.

        Returns
        -------
        dict
            Dictionary mapping DV names to control point counts
        """
        if not self._initialized:
            raise RuntimeError("Builder not initialized. Call initialize() first.")
        return self._dv_info.copy()

    def get_initial_coordinates(self) -> np.ndarray:
        """
        Get initial surface coordinates.

        Returns
        -------
        ndarray
            Flattened initial coordinates [x0, y0, z0, x1, y1, z1, ...]
        """
        if not self._initialized:
            raise RuntimeError("Builder not initialized. Call initialize() first.")
        return self._initial_coords.copy()
