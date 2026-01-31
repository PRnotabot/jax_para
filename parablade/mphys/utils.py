"""
Utility functions for ParaBlade MPhys integration.

Provides helpers for design variable handling and coordinate transformations.
"""

import numpy as np
from typing import Dict, List, Tuple, Any


def get_dv_names_for_parametrization(parametrization_type: str, ndim: int = 3) -> Tuple[List[str], List[str]]:
    """
    Get design variable names based on parametrization type.

    Parameters
    ----------
    parametrization_type : str
        Either 'CAMBER_THICKNESS' or 'CONNECTING_ARCS'
    ndim : int
        Number of dimensions (2 or 3)

    Returns
    -------
    section_dvs : list of str
        Design variable names for blade sections
    meridional_dvs : list of str
        Design variable names for meridional channel (3D only)
    """
    meridional_channel_names = [
        'x_leading', 'y_leading', 'z_leading',
        'x_trailing', 'z_trailing',
        'x_hub', 'z_hub',
        'x_shroud', 'z_shroud'
    ]

    blade_section_connecting_arcs = [
        'stagger', 'theta_in', 'theta_out',
        'wedge_in', 'wedge_out',
        'radius_in', 'radius_out',
        'dist_1', 'dist_2', 'dist_3', 'dist_4'
    ]

    blade_section_camber_thickness = [
        'stagger', 'theta_in', 'theta_out',
        'radius_in', 'radius_out',
        'dist_in', 'dist_out',
        'thickness_upper_1', 'thickness_upper_2', 'thickness_upper_3',
        'thickness_upper_4', 'thickness_upper_5', 'thickness_upper_6',
        'thickness_lower_1', 'thickness_lower_2', 'thickness_lower_3',
        'thickness_lower_4', 'thickness_lower_5', 'thickness_lower_6'
    ]

    if parametrization_type.upper() == 'CONNECTING_ARCS':
        section_dvs = blade_section_connecting_arcs
    elif parametrization_type.upper() == 'CAMBER_THICKNESS':
        section_dvs = blade_section_camber_thickness
    else:
        raise ValueError(f"Unknown parametrization type: {parametrization_type}")

    if ndim == 3:
        meridional_dvs = meridional_channel_names
    else:
        meridional_dvs = []

    return section_dvs, meridional_dvs


def get_dv_info_from_config(config: Dict[str, Any]) -> Dict[str, int]:
    """
    Extract design variable names and control point counts from config.

    Parameters
    ----------
    config : dict
        ParaBlade configuration dictionary

    Returns
    -------
    dv_info : dict
        Dictionary mapping DV name to number of control points
    """
    parametrization_type = config.get('PARAMETRIZATION_TYPE', 'CAMBER_THICKNESS')
    ndim = int(config.get('NDIM', [3])[0]) if isinstance(config.get('NDIM'), list) else int(config.get('NDIM', 3))

    section_dvs, meridional_dvs = get_dv_names_for_parametrization(parametrization_type, ndim)

    dv_info = {}
    for dv_name in section_dvs + meridional_dvs:
        if dv_name in config:
            val = config[dv_name]
            if isinstance(val, (list, np.ndarray)):
                dv_info[dv_name] = len(val)
            else:
                dv_info[dv_name] = 1
        else:
            # Default to 1 control point if not in config
            dv_info[dv_name] = 1

    return dv_info


def flatten_dv_dict(dv_control_points: Dict[str, List[float]], dv_names: List[str]) -> np.ndarray:
    """
    Flatten control points dictionary to 1D array for OpenMDAO.

    Parameters
    ----------
    dv_control_points : dict
        Dictionary mapping DV names to lists of control point values
    dv_names : list of str
        Ordered list of DV names to include

    Returns
    -------
    flat_array : ndarray
        Flattened 1D array of all control point values
    """
    values = []
    for name in dv_names:
        if name in dv_control_points:
            val = dv_control_points[name]
            if isinstance(val, (list, np.ndarray)):
                values.extend(val)
            else:
                values.append(val)
    return np.array(values)


def unflatten_to_dv_dict(flat_array: np.ndarray, dv_info: Dict[str, int],
                          dv_names: List[str]) -> Dict[str, List[float]]:
    """
    Reconstruct control points dictionary from flattened array.

    Parameters
    ----------
    flat_array : ndarray
        Flattened 1D array of control point values
    dv_info : dict
        Dictionary mapping DV names to number of control points
    dv_names : list of str
        Ordered list of DV names

    Returns
    -------
    dv_dict : dict
        Dictionary mapping DV names to lists of control point values
    """
    dv_dict = {}
    idx = 0
    for name in dv_names:
        n_cp = dv_info.get(name, 1)
        dv_dict[name] = list(flat_array[idx:idx + n_cp])
        idx += n_cp
    return dv_dict


def get_camberline_dv_info() -> Dict[str, int]:
    """
    Get minimal DV info for camberline-only computation.

    Returns
    -------
    dv_info : dict
        Dictionary with camberline DV names and sizes (all size 1)
    """
    return {
        'stagger': 1,
        'theta_in': 1,
        'theta_out': 1,
        'dist_in': 1,
        'dist_out': 1,
    }
