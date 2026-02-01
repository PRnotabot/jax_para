import jax
import jax.numpy as jnp
from functools import partial
from parablade.jax_geometry.jax_definitions import (
    evaluate_bspline_curve_jax, 
    transfinite_interpolation_jax,
    bilinear_interpolation_jax
)
from parablade.jax_geometry.jax_blade_2d import generate_blade_2d_jax

# -------------------------------------------------------------------------------------------------------------------- #
# Integration Helpers
# -------------------------------------------------------------------------------------------------------------------- #
@jax.jit
def gauss_legendre_quad_10pt(func, a, b):
    """
    10-point Gauss-Legendre quadrature for integral(func, a, b).
    func must be vectorizable.
    """
    # Roots (xi) and weights (wi) for n=10, defined on [-1, 1]
    # Source: https://pomax.github.io/bezierinfo/legendre-gauss.html
    xi = jnp.array([
        -0.9739065285, -0.8650633667, -0.6794095683, -0.4333953941, -0.1488743390,
        0.1488743390, 0.4333953941, 0.6794095683, 0.8650633667, 0.9739065285
    ])
    wi = jnp.array([
        0.0666713443, 0.1494513492, 0.2190863625, 0.2692667193, 0.2955242247,
        0.2955242247, 0.2692667193, 0.2190863625, 0.1494513492, 0.0666713443
    ])
    
    # Transform to [a, b]
    # x = 0.5 * (b - a) * xi + 0.5 * (a + b)
    # dx = 0.5 * (b - a)
    factor = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    x_nodes = factor * xi + mid
    
    y_nodes = func(x_nodes)
    
    return factor * jnp.sum(wi * y_nodes)

def make_meridional_channel_funcs(design_variables, config_statics):
    # This just returns closures or structs that can be used to eval x, z
    # Since we need JAX compatibility, we will put this inside the JITted function or pass DVs
    pass

# -------------------------------------------------------------------------------------------------------------------- #
# 3D Mapping Logic
# -------------------------------------------------------------------------------------------------------------------- #
@partial(jax.jit, static_argnames=['p_meridional'])
def eval_meridional_tfi(
    u_grid, v_fixed, 
    x_leading_cp, x_trailing_cp, x_hub_cp, x_shroud_cp,
    z_leading_cp, z_trailing_cp, z_hub_cp, z_shroud_cp,
    U_leading, U_trailing, U_hub, U_shroud,
    p_meridional
):
    """
    Evaluate meridional channel TFI at specific v_fixed for many u_grid points.
    Returns x_vals, z_vals.
    """
    # Curves
    # Boundary curves depend on u or v?
    # x_leading(v), x_trailing(v)
    # x_hub(u), x_shroud(u)
    
    # v is fixed scalar (or array of same size as u_grid if mapped properly, but here v_fixed implies one section)
    # Actually, u_grid is array (N_u), v_fixed is scalar.
    
    # C1 (West) = Leading (v)
    # C3 (East) = Trailing (v)
    # C2 (South) = Hub (u)
    # C4 (North) = Shroud (u)
    
    # Eval boundaries
    # Note: v_fixed is scalar, but bs_eval expects array
    v_arr = jnp.full_like(u_grid, v_fixed)
    
    # Leading/Trailing are functions of v
    c1_x = evaluate_bspline_curve_jax(x_leading_cp.reshape(1, -1), p_meridional, U_leading, v_arr).flatten()
    c3_x = evaluate_bspline_curve_jax(x_trailing_cp.reshape(1, -1), p_meridional, U_trailing, v_arr).flatten()
    
    c1_z = evaluate_bspline_curve_jax(z_leading_cp.reshape(1, -1), p_meridional, U_leading, v_arr).flatten()
    c3_z = evaluate_bspline_curve_jax(z_trailing_cp.reshape(1, -1), p_meridional, U_trailing, v_arr).flatten()
    
    # Hub/Shroud are functions of u
    c2_x = evaluate_bspline_curve_jax(x_hub_cp.reshape(1, -1), p_meridional, U_hub, u_grid).flatten()
    c4_x = evaluate_bspline_curve_jax(x_shroud_cp.reshape(1, -1), p_meridional, U_shroud, u_grid).flatten()
    
    c2_z = evaluate_bspline_curve_jax(z_hub_cp.reshape(1, -1), p_meridional, U_hub, u_grid).flatten()
    c4_z = evaluate_bspline_curve_jax(z_shroud_cp.reshape(1, -1), p_meridional, U_shroud, u_grid).flatten()
    
    # Corners
    # P12 = Leading-Hub (v=0) of Leading curve? 
    # TFI definition:
    # P12: West-South intersection
    # P23: South-East 
    # P34: East-North
    # P41: North-West
    
    # C1(0), C2(0) etc.
    # Assuming standard orientation:
    # C1: v-dir (West)
    # C2: u-dir (South)
    # P12 = C1(0) = C2(0)
    
    # We can fetch endpoints from control points directly if clamped
    # x_leading[0], x_hub[0]
    p12_x = x_leading_cp[0]
    p23_x = x_hub_cp[-1] # or x_trailing[0]? South-East
    p34_x = x_trailing_cp[-1]
    p41_x = x_shroud_cp[0] # or x_leading[-1]? North-West
    
    # Let's map to corners carefully
    # West: Leading Edge (v) from Hub to Shroud?
    # South: Hub (u) from LE to TE?
    # East: Trailing Edge (v) from Hub to Shroud?
    # North: Shroud (u) from LE to TE?
    
    # P12 = Intersection West(0) and South(0) = LE_Hub
    # P23 = Intersection South(1) and East(0) = TE_Hub
    # P34 = Intersection East(1) and North(1) = TE_Shroud ? 
    # No, East(1) and North(1).
    # P41 = Intersection North(0) and West(1) = LE_Shroud
    
    # TFI corners (scalar)
    P12_x = x_leading_cp[0]
    P23_x = x_trailing_cp[0] # Assumes x_hub connects le[0] to tr[0]
    P34_x = x_trailing_cp[-1]
    P41_x = x_leading_cp[-1]
    
    P12_z = z_leading_cp[0]
    P23_z = z_trailing_cp[0]
    P34_z = z_trailing_cp[-1]
    P41_z = z_leading_cp[-1]
    
    # Broadcast corners to (N,)
    P12_x_arr = jnp.full_like(u_grid, P12_x)
    P23_x_arr = jnp.full_like(u_grid, P23_x)
    P34_x_arr = jnp.full_like(u_grid, P34_x)
    P41_x_arr = jnp.full_like(u_grid, P41_x)
    
    P12_z_arr = jnp.full_like(u_grid, P12_z)
    P23_z_arr = jnp.full_like(u_grid, P23_z)
    P34_z_arr = jnp.full_like(u_grid, P34_z)
    P41_z_arr = jnp.full_like(u_grid, P41_z)
    
    # Do TFI
    x_grid = transfinite_interpolation_jax(
        c1_x, c2_x, c3_x, c4_x, 
        P12_x_arr, P23_x_arr, P34_x_arr, P41_x_arr, 
        u_grid, v_arr
    )
    z_grid = transfinite_interpolation_jax(
        c1_z, c2_z, c3_z, c4_z, 
        P12_z_arr, P23_z_arr, P34_z_arr, P41_z_arr, 
        u_grid, v_arr
    )
    
    return x_grid, z_grid

@jax.jit
def compute_arc_length_jax(x_func, z_func, t_min, t_max):
    # x_func(t), z_func(t) return arrays
    # Differential: sqrt(dx/dt^2 + dz/dt^2)
    # Using central diff inside the quadrature? 
    # Or autodiff.
    
    def integrand(t):
        # We need derivatives.
        # Use jax.jvp or jax.grad
        # But x_func(t) might be complex TFI.
        # Let's use simple finite difference or autodiff if efficient.
        
        # Autodiff wrapper for scalar t
        # return scalar speed
        
        # Vectorized eval for quad
        t_arr = jnp.atleast_1d(t)
        
        # d/dt
        x_val, x_grad = jax.jvp(x_func, (t_arr,), (jnp.ones_like(t_arr),))
        z_val, z_grad = jax.jvp(z_func, (t_arr,), (jnp.ones_like(t_arr),))
        
        return jnp.sqrt(x_grad**2 + z_grad**2)

    return gauss_legendre_quad_10pt(integrand, t_min, t_max)

# -------------------------------------------------------------------------------------------------------------------- #
# Main Generator Loop
# -------------------------------------------------------------------------------------------------------------------- #
@partial(jax.jit, static_argnames=['N_u_interp', 'N_v_interp', 'p_dv', 'p_meridional', 'N_blade_sample'])
def generate_blade_grid_jax(
    design_variables, # Dict of JAX arrays
    N_u_interp, 
    N_v_interp,
    p_dv, # Degree of DV splines
    p_meridional, 
    N_blade_sample,
    cascade_type_linear # bool
):
    """
    Generate the 3D grid [3, N_u, N_v] of the blade.
    """
    
    # 1. Prepare Meridional Channel Setup
    # -----------------------------------
    # Assuming standard names used in DV dict
    x_leading = design_variables['x_leading']
    x_trailing = design_variables['x_trailing']
    x_hub = design_variables['x_hub']
    x_shroud = design_variables['x_shroud']
    z_leading = design_variables['z_leading']
    z_trailing = design_variables['z_trailing']
    z_hub = design_variables['z_hub']
    z_shroud = design_variables['z_shroud']
    y_leading_dv = design_variables['y_leading'] # Function of v
    
    # Construct Meriodional Knots (assuming clamped uniform or checking config - simplified here)
    # We construct U vectors on the fly based on shape 
    def make_U(cp, p):
        n = cp.shape[0] - 1
        return jnp.concatenate([jnp.zeros(p), jnp.linspace(0, 1, n - p + 2), jnp.ones(p)])
        
    U_leading = make_U(x_leading, p_meridional)
    U_trailing = make_U(x_trailing, p_meridional)
    U_hub = make_U(x_hub, p_meridional)
    U_shroud = make_U(x_shroud, p_meridional)
    
    # 2. Section Loop
    # ---------------
    v_sections = jnp.linspace(0, 1, N_v_interp)
    u_blade_sections = jnp.linspace(0, 1, N_u_interp)

    def process_section(v_sec):
        # A. Evaluate DVs for this section
        # --------------------------------
        # Helper to eval DV
        def eval_dv(name):
            cp = design_variables[name]
            U = make_U(cp, p_dv)
            # cp is (n_dvs,), reshape to (1, n_dvs) for generic curve eval
            val = evaluate_bspline_curve_jax(cp.reshape(1, -1), p_dv, U, jnp.array([v_sec]))
            return val[0, 0] # Extract scalar
        
        stagger = eval_dv('stagger')
        theta_in = eval_dv('theta_in')
        theta_out = eval_dv('theta_out')
        radius_in = eval_dv('radius_in')
        radius_out = eval_dv('radius_out')
        dist_in = eval_dv('dist_in')
        dist_out = eval_dv('dist_out')
        
        # Thickness DVs (Lists)
        t_upper = jnp.array([eval_dv(f'thickness_upper_{i}') for i in range(1, 7)])
        t_lower = jnp.array([eval_dv(f'thickness_lower_{i}') for i in range(1, 7)])
        
        # B. Generate 2D Blade (Upper/Lower concatenated)
        # -----------------------------------------------
        # generate_blade_2d_jax returns Control Points of the surface splines
        P_upper, P_lower, U_surf, p_surf = generate_blade_2d_jax(
            stagger, theta_in, theta_out, 
            radius_in, radius_out, 
            dist_in, dist_out,
            t_upper, t_lower, N_blade_sample
        )
        
        # We need to evaluate the 2D blade coords at u_blade_sections
        # u_blade_sections covers [0, 1].
        # 0..0.5 maps to Lower, 0.5..1 maps to Upper.
        # But wait, logic in `get_section_coordinates` was:
        # u_lower = (u[0..0.5] - 0) / 0.5
        # u_upper = (u[0.5..1] - 0.5) / 0.5
        
        # Let's map u_blade_sections values to Lower or Upper
        # This is hard to vectorize with 'where' if we want to call different splines.
        # Easier: Split u_blade_sections into two halves (N_u/2)
        # Assuming N_u_interp is even? Or use gather.
        
        # We can just sample fixed number of points for Lower and Upper separately and concat.
        # But `compute_blade_grid_jax` expects `N_u_interp` total points.
        
        mask_lower = u_blade_sections < 0.5
        mask_upper = u_blade_sections >= 0.5
        
        u_query_lower = u_blade_sections * 2.0 
        u_query_upper = (u_blade_sections - 0.5) * 2.0
        
        # Evaluate Lower
        coords_lower = evaluate_bspline_curve_jax(P_lower, p_surf, U_surf, u_query_lower) # (2, Nu)
        
        # Evaluate Upper
        coords_upper = evaluate_bspline_curve_jax(P_upper, p_surf, U_surf, u_query_upper) # (2, Nu)
        
        # Combine
        # Select from coords_lower where mask_lower, etc.
        coords_2d = jnp.where(mask_lower[None, :], coords_lower, coords_upper) # (2, Nu)
        
        x_2d = coords_2d[0, :] # Meridional (chord)
        y_2d = coords_2d[1, :] # Tangential
        
        # C. Map to 3D
        # ------------
        # Normalize x_2d to [0, 1] for TFI u-parameter
        # Original: uu_section = (x - min + eps) / (max - min + 2eps)
        # We assume x_2d ranges approx 0 to chord*cos(stagger)? 
        # Blade2D coords are generated based on LE at (0,0) and TE at ...
        x_min = jnp.min(x_2d)
        x_max = jnp.max(x_2d)
        # Avoid div zero
        denom = x_max - x_min
        denom = jnp.where(denom == 0, 1.0, denom)
        
        uu_section = (x_2d - x_min) / denom
        
        # Eval Meridional TFI -> x_3d, z_3d
        # x_3d corresponds to Axial, z_3d to Radial
        x_3d, z_3d = eval_meridional_tfi(
            uu_section, v_sec,
            x_leading, x_trailing, x_hub, x_shroud,
            z_leading, z_trailing, z_hub, z_shroud,
            U_leading, U_trailing, U_hub, U_shroud,
            p_meridional
        )
        
        # Arc Length scaling for y
        # We need arc length of the streamline (const v_sec)
        # Define closurized functions for arc length integral
        def m_line_func_x(u_param):
            x, _ = eval_meridional_tfi(
                u_param, v_sec,
                x_leading, x_trailing, x_hub, x_shroud,
                z_leading, z_trailing, z_hub, z_shroud,
                U_leading, U_trailing, U_hub, U_shroud,
                p_meridional
            )
            return x.flatten() # Ensure 1D
            
        def m_line_func_z(u_param):
            _, z = eval_meridional_tfi(
                u_param, v_sec,
                x_leading, x_trailing, x_hub, x_shroud,
                z_leading, z_trailing, z_hub, z_shroud,
                U_leading, U_trailing, U_hub, U_shroud,
                p_meridional
            )
            return z.flatten()

        arc_len = compute_arc_length_jax(m_line_func_x, m_line_func_z, 0.0, 1.0)
        
        # y_leading offset
        # y_leading is DV function of v_sec
        y_lead_val = evaluate_bspline_curve_jax(y_leading_dv.reshape(1, -1), p_dv, make_U(y_leading_dv, p_dv), jnp.array([v_sec]))[0, 0]
        
        y_3d_unrolled = y_lead_val + y_2d * arc_len
        
        # Transform to Cartesian
        # LINEAR: X=x, Y=y, Z=z
        # ANNULAR: X=x, Y=z*sin(y/z), Z=z*cos(y/z)
        
        if cascade_type_linear:
            X = x_3d
            Y = y_3d_unrolled
            Z = z_3d
        else:
            X = x_3d
            theta = y_3d_unrolled / z_3d
            Y = z_3d * jnp.sin(theta)
            Z = z_3d * jnp.cos(theta)
            
        return jnp.stack([X, Y, Z], axis=0) # (3, N_u)
        
    # Scan/Map over sections
    # vmap is perfect here
    grid_sections = jax.vmap(process_section)(v_sections) # (N_v, 3, N_u)
    
    # Transpose to (3, N_u, N_v) for compatibility with bilinear interp
    grid_final = jnp.moveaxis(grid_sections, 0, 2)
    
    return grid_final

# -------------------------------------------------------------------------------------------------------------------- #
# High-Level Interface
# -------------------------------------------------------------------------------------------------------------------- #
@partial(jax.jit, static_argnames=['N_u_interp', 'N_v_interp', 'p_dv', 'p_meridional', 'N_blade_sample', 'cascade_type_linear'])
def get_blade_surface_jax(
    design_variables,
    u_query,
    v_query,
    N_u_interp,
    N_v_interp,
    p_dv,
    p_meridional,
    N_blade_sample,
    cascade_type_linear
):
    """
    Compute blade surface coordinates at arbitrary u_query, v_query points.
    Backprop-compatible.
    """
    # 1. Generate the support grid
    # Grid shape: (3, N_u_interp, N_v_interp)
    # Corrected shape from generate_blade_grid_jax: 
    # vmap(process_section)(v_sections) -> (N_v, 3, N_u)
    # moveaxis(..., 0, 2) -> (3, N_u, N_v)
    
    grid = generate_blade_grid_jax(
        design_variables,
        N_u_interp=N_u_interp,
        N_v_interp=N_v_interp,
        p_dv=p_dv,
        p_meridional=p_meridional,
        N_blade_sample=N_blade_sample,
        cascade_type_linear=cascade_type_linear
    )
    
    # 2. Interpolate
    # We use bilinear interpolation on the grid.
    # We need unit-spaced grid for simple bilinear logic, i.e. x in [0, 1], y in [0, 1]
    # The grid covers u=[0,1], v=[0,1].
    # u_query and v_query are in [0,1].
    
    # Grid coordinates
    u_grid_vals = jnp.linspace(0, 1, N_u_interp)
    v_grid_vals = jnp.linspace(0, 1, N_v_interp)
    
    # Vectorized interpolation
    # bilinear_interpolation_jax handles arrays
    
    # x component
    x_surf = bilinear_interpolation_jax(u_grid_vals, v_grid_vals, grid[0], u_query, v_query, N_u_interp, N_v_interp)
    y_surf = bilinear_interpolation_jax(u_grid_vals, v_grid_vals, grid[1], u_query, v_query, N_u_interp, N_v_interp)
    z_surf = bilinear_interpolation_jax(u_grid_vals, v_grid_vals, grid[2], u_query, v_query, N_u_interp, N_v_interp)
    
    return jnp.stack([x_surf, y_surf, z_surf], axis=0) # (3, N_query)


