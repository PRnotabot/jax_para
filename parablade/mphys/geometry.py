"""
OpenMDAO components for ParaBlade geometry computation.

Provides ExplicitComponent implementations for use with OpenMDAO/MPhys.
"""

import copy
import numpy as np
from typing import Dict, List, Optional, Any, TYPE_CHECKING

try:
    import openmdao.api as om
except ImportError:
    raise ImportError("OpenMDAO is required for ParaBlade MPhys integration. "
                      "Install with: pip install openmdao")

try:
    import jax
    import jax.numpy as jnp
    from parablade.jax_geometry.jax_blade_3d import get_blade_surface_jax
except ImportError:
    jax = None
    print("Warning: JAX not found. ParaBlade AD features will be disabled.")

if TYPE_CHECKING:
    from parablade.blade_3D import Blade3D


class ParaBladeMeshCoords(om.ExplicitComponent):
    """
    Component outputting initial surface mesh coordinates.

    This component provides the initial (baseline) blade surface coordinates
    for mesh coupling in MPhys scenarios.

    Parameters
    ----------
    initial_coords : ndarray
        Flattened initial surface coordinates
    ndim : int
        Number of dimensions (2 or 3)
    """

    def initialize(self):
        self.options.declare('initial_coords', types=np.ndarray)
        self.options.declare('ndim', types=int, default=3)

    def setup(self):
        initial_coords = self.options['initial_coords']

        # Output initial coordinates with MPhys tag
        self.add_output(
            'x_geometry0',
            val=initial_coords,
            shape=initial_coords.shape,
            desc='Initial blade surface coordinates',
            tags=['mphys_coordinates'],
        )

    def mphys_add_coordinate_input(self):
        """MPhys interface for adding coordinate inputs."""
        initial_coords = self.options['initial_coords']
        self.add_input(
            'x_geometry0_points',
            shape_by_conn=True,
            desc='Blade surface with geometry changes',
        )
        return 'x_geometry0_points', initial_coords

    def mphys_get_surface_mesh(self):
        """MPhys interface to get surface mesh."""
        return self.options['initial_coords']

    def compute(self, inputs, outputs):
        if 'x_geometry0_points' in inputs:
            outputs['x_geometry0'] = inputs['x_geometry0_points']
        else:
            outputs['x_geometry0'] = self.options['initial_coords']


class ParaBladeGeometry(om.ExplicitComponent):
    """
    Component computing blade surface coordinates from design variables.

    This component wraps ParaBlade's Blade3D class to provide blade surface
    geometry as a function of design variable inputs.

    Parameters
    ----------
    blade : Blade3D
        ParaBlade Blade3D instance (pre-initialized)
    config : dict
        ParaBlade configuration dictionary
    dv_info : dict
        Dictionary mapping DV names to control point counts
    initial_coords : ndarray
        Initial flattened surface coordinates
    """

    def initialize(self):
        self.options.declare('blade', recordable=False)
        self.options.declare('config', types=dict)
        self.options.declare('dv_info', types=dict)
        self.options.declare('initial_coords', types=np.ndarray)

    def setup(self):
        blade = self.options['blade']
        dv_info = self.options['dv_info']
        initial_coords = self.options['initial_coords']
        config = self.options['config']

        self._blade = blade
        self._dv_info = dv_info
        self._config = copy.deepcopy(config)
        self._dv_names = list(dv_info.keys())
        self._n_coords = len(initial_coords)

        # Cache for sensitivity computation
        self._cached_sensitivity = None
        self._last_dv_values = None
        
        # JAX setup
        self._use_jax = jax is not None
        if self._use_jax:
            # Pre-compile the JAX function and its VJP
            # We don't need to explicitly jit here as the function is already jitted,
            # but we prepare the function signature.
            pass

        # Add inputs for each design variable
        for dv_name, n_cp in dv_info.items():
            # Get default value from config
            if dv_name in config:
                default_val = config[dv_name]
                if isinstance(default_val, list):
                    default_val = np.array(default_val)
                elif not isinstance(default_val, np.ndarray):
                    default_val = np.array([default_val])
            else:
                default_val = np.zeros(n_cp)

            self.add_input(
                dv_name,
                val=default_val,
                shape=n_cp,
                desc=f'Design variable: {dv_name}',
            )

        # Add output for surface coordinates
        self.add_output(
            'x_geometry',
            val=initial_coords,
            shape=self._n_coords,
            desc='Blade surface coordinates',
            tags=['mphys_coupling'],
        )

        # Declare partials - will be computed via complex step
        self.declare_partials('x_geometry', '*')

    def compute(self, inputs, outputs):
        """Compute blade surface coordinates from design variables."""
        blade = self._blade

        # Update design variable control points in blade
        new_cp = {}
        for dv_name in self._dv_names:
            val = inputs[dv_name]
            if isinstance(val, np.ndarray):
                new_cp[dv_name] = list(val)
            else:
                new_cp[dv_name] = [val]

        # Update blade with new control points
        # Note: update_DVs_control_points needs the full config
        config_update = copy.deepcopy(self._config)
        for dv_name, val in new_cp.items():
            config_update[dv_name] = val

        blade.update_DVs_control_points(config_update)
        blade.OPERATION_TYPE = 'GEOMETRY'
        blade.make_blade()

        # Extract coordinates
        coords = np.real(blade.surface_coordinates)
        outputs['x_geometry'] = coords.flatten(order='C')

        # Invalidate sensitivity cache
        self._cached_sensitivity = None
        self._last_dv_values = {dv: inputs[dv].copy() for dv in self._dv_names}

    def compute_jacvec_product(self, inputs, d_inputs, d_outputs, mode):
        """
        Compute Jacobian-vector product using JAX reverse-mode AD.
        Fallback to complex-step if JAX is unavailable.
        """
        if mode != 'rev':
            return

        if 'x_geometry' not in d_outputs:
            return
            
        seed = d_outputs['x_geometry']
        
        # Use JAX if available
        if self._use_jax and self._blade.PARAMETRIZATION_TYPE == 'CAMBER_THICKNESS':
            self._compute_jacvec_product_jax(inputs, d_inputs, seed)
            return

        blade = self._blade

        # Check if we need to recompute sensitivity
        needs_recompute = self._cached_sensitivity is None
        if not needs_recompute and self._last_dv_values is not None:
            for dv_name in self._dv_names:
                if not np.allclose(inputs[dv_name], self._last_dv_values.get(dv_name, [])):
                    needs_recompute = True
                    break

        # Compute sensitivity using complex step
        if needs_recompute:
            blade.OPERATION_TYPE = 'SENSITIVITY'
            self._cached_sensitivity = blade.get_surface_sensitivity(
                blade.u, blade.v,
                method='complex_step',
                step=1e-30
            )
            self._last_dv_values = {dv: inputs[dv].copy() for dv in self._dv_names}

        sensitivity = self._cached_sensitivity

        # Compute dFdDV = seed^T * dCoords/dDV for each DV
        ndim = blade.NDIM
        for dv_name in self._dv_names:
            if dv_name not in d_inputs:
                continue

            n_cp = self._dv_info[dv_name]
            dv_gradient = np.zeros(n_cp)

            for i_cp in range(n_cp):
                sens_key = f'{dv_name}_{i_cp}'
                if sens_key in sensitivity:
                    sens = sensitivity[sens_key]
                    # Reshape seed to match sensitivity shape (ndim, n_points)
                    seed_reshaped = seed.reshape((ndim, -1), order='C')
                    # Dot product: sum over all coordinates
                    dv_gradient[i_cp] = np.sum(sens * seed_reshaped)

            d_inputs[dv_name] += dv_gradient

    def _compute_jacvec_product_jax(self, inputs, d_inputs, seed):
        """JAX implementation of reverse pass."""
        blade = self._blade
        
        # 1. Prepare Inputs
        # -----------------
        # Merge inputs with config to get full DVs
        full_dvs = {}
        for k, v in self._config.items():
            # Skip non-DV config items? 
            # We assume config contains default DV values.
            # We convert to JAX arrays.
            if isinstance(v, (list, np.ndarray, float, int)):
                 full_dvs[k] = jnp.asarray(v)
        
        # Overwrite with active inputs
        dv_keys_ordered = []
        dv_vals_list = []
        
        # We need to construct a dictionary of JAX arrays for the function
        # But jax.vjp needs to differentiate w.r.t specific args.
        # If we pass a dict, JAX can differentiate w.r.t. dict values.
        
        for dv_name in self._dv_names:
            full_dvs[dv_name] = jnp.asarray(inputs[dv_name])
            
        # 2. Call VJP
        # -----------
        # We define a wrapper that takes only the dict of DVs
        
        # Static Parameters
        N_u_interp = 500 # Default
        N_v_interp = blade.N_SECTIONS
        p_dv = 3
        p_meridional = 3
        N_blade_sample = 10
        cascade_type_linear = (blade.CASCADE_TYPE == 'LINEAR')
        
        u_query = jnp.asarray(blade.u)
        v_query = jnp.asarray(blade.v)
        
        def func_to_diff(dvs):
            coords = get_blade_surface_jax(
                dvs,
                u_query, v_query,
                N_u_interp, N_v_interp,
                p_dv, p_meridional, N_blade_sample,
                cascade_type_linear
            )
            # Flatten to match seed
            # OM coords are (x1, y1, z1, x2, y2, z2...) order='C' ? 
            # ParaBladeGeometry outputs val.flatten(order='C').
            # Val is (3, N).
            # Flatten 'C': x1, y1, z1, x2, y2, z2... No.
            # (3, N) 'C' flatten: row0, row1, row2.
            # i.e. All X, then All Y, then All Z.
            # Let's check compute(): outputs['x'] = coords.flatten(order='C').
            # coords is (3, N). 
            # So it is [x_0, x_1, ... x_N, y_0, ..., z_N].
            
            return coords.flatten(order='C')

        # VJP
        # We only pass full_dvs. JAX will return gradients for ALL keys in full_dvs.
        # We only care about the ones in d_inputs.
        
        # primals, vjp_fun = jax.vjp(func_to_diff, full_dvs)
        # But full_dvs contains non-differentiable stuff? (strings?)
        # Filter full_dvs to only numeric arrays.
        
        active_dvs = {k: v for k, v in full_dvs.items() if isinstance(v, (jax.Array, np.ndarray, float))}
        
        # We need to capture the non-active ones?
        # get_blade_surface_jax takes `design_variables` dict.
        # We pass active_dvs. If some keys are missing (strings), hopefully they aren't used in calculation.
        # Strings in config: CASCADE_TYPE etc. are handled by statics or not used in numerical ops.
        # get_blade_surface_jax uses `design_variables['x_leading']` etc.
        
        _, vjp_fun = jax.vjp(func_to_diff, active_dvs)
        
        # Backprop
        d_dvs_all = vjp_fun(jnp.asarray(seed))[0]
        
        # 3. Accumulated Gradients
        # ------------------------
        for dv_name in self._dv_names:
            if dv_name in d_inputs and dv_name in d_dvs_all:
                d_inputs[dv_name] += np.array(d_dvs_all[dv_name])


class CamberlineComponent(om.ExplicitComponent):
    """
    Simplified component for camberline-only computation.

    This is a minimal test case that computes only the camberline
    (no thickness) using 5 design variables.

    Parameters
    ----------
    n_points : int
        Number of points along the camberline
    """

    def initialize(self):
        self.options.declare('n_points', types=int, default=100)

    def setup(self):
        n_points = self.options['n_points']

        # 5 camberline-specific design variables
        self.add_input('stagger', val=0.0, units='deg', desc='Stagger angle')
        self.add_input('theta_in', val=45.0, units='deg', desc='Inlet metal angle')
        self.add_input('theta_out', val=-45.0, units='deg', desc='Outlet metal angle')
        self.add_input('dist_in', val=0.3, desc='Inlet control distance')
        self.add_input('dist_out', val=0.3, desc='Outlet control distance')

        # Camberline coordinate outputs
        self.add_output('camberline_x', shape=n_points, desc='Camberline x-coordinates')
        self.add_output('camberline_y', shape=n_points, desc='Camberline y-coordinates')

        # Declare partials - will be computed via FD for now
        self.declare_partials('*', '*', method='fd', step=1e-6)

    def compute(self, inputs, outputs):
        """Compute camberline coordinates."""
        from parablade.blade_2D_camber_thickness import Blade2DCamberThickness

        n_points = self.options['n_points']

        # Build section variables dict with required values
        # Units: angles in degrees, distances dimensionless
        section_vars = {
            'stagger': np.array([float(inputs['stagger'])]),
            'theta_in': np.array([float(inputs['theta_in'])]),
            'theta_out': np.array([float(inputs['theta_out'])]),
            'dist_in': np.array([float(inputs['dist_in'])]),
            'dist_out': np.array([float(inputs['dist_out'])]),
            # Minimal values for other required parameters
            'radius_in': np.array([0.02]),
            'radius_out': np.array([0.01]),
        }

        # Add dummy thickness values (required by constructor but not used for camberline)
        for i in range(1, 7):
            section_vars[f'thickness_upper_{i}'] = np.array([0.05])
            section_vars[f'thickness_lower_{i}'] = np.array([0.05])

        # Create blade section and extract camberline
        blade = Blade2DCamberThickness(section_vars)

        # Evaluate camberline at uniform u values
        u = np.linspace(0.0, 1.0, n_points)
        coords = blade.get_camberline_coordinates(u)

        outputs['camberline_x'] = np.real(coords[0, :])
        outputs['camberline_y'] = np.real(coords[1, :])
