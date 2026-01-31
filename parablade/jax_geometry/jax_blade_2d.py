import jax
import jax.numpy as jnp
from functools import partial
from parablade.jax_geometry.jax_definitions import evaluate_bspline_curve_jax, get_basis_polynomials_jax

# -------------------------------------------------------------------------------------------------------------------- #
# G2 Continuity Helpers
# -------------------------------------------------------------------------------------------------------------------- #
@jax.jit
def get_start_G2_control_point_jax(P, p, U, normal, curvature):
    """
    Compute P1 for G2 continuity at u=0.
    P: (ndim, n+1) control points
    """
    # Constants from derivatives
    a_1 = p / U[p + 1]
    
    k = p * (p - 1) / U[p + 1]
    b_2 = 1.0 / U[p + 2] * k
    
    # Geometry
    P0 = P[:, 0]
    P2 = P[:, 1]
    
    vec_02 = P2 - P0
    dist_02 = jnp.linalg.norm(vec_02)
    
    # Cosine of angle between chord P0-P2 and normal
    # Clip for numerical stability
    cos_alpha = jnp.dot(vec_02, normal) / dist_02
    cos_alpha = jnp.clip(cos_alpha, -1.0, 1.0)
    alpha = jnp.arccos(cos_alpha)
    
    # Distance to P1
    # Check for zero curvature or other singularities
    # curvature = 1/R
    # If curvature is 0 (infinite radius), this formula blows up. 
    # In standard logic, curvature is input as 1/radius_in, which is non-zero.
    
    sin_alpha = jnp.sin(alpha)
    # Avoid sqrt of negative or zero if alignment is perfect
    term_inside = (b_2 / (a_1**2) / curvature) * dist_02 * sin_alpha
    dist_01 = jnp.sqrt(jnp.abs(term_inside)) # Use abs to be safe against float error
    
    P1 = P0 + normal * dist_01
    return P1

@jax.jit
def get_end_G2_control_point_jax(P, p, U, normal, curvature):
    """
    Compute P_new for G2 continuity at u=1.
    P: (ndim, n+1) control points
    """
    # Using negative indexing equivalent relative to knots
    # In JAX/NumPy: U[-1] is last, U[-2] is second to last
    # Original code:
    # m = len(U) - 1
    # n = m - p - 1 -> number of control points - 1
    # a_1 = -p / (1 - U[n])
    # b_2 = 1 / (1 - U[n - 1]) * k
    
    # For clamped knot vector of size r+1, U[n+1]=1, U[n]=1... for multiplicity p+1
    # The knot U[n] refers to the last non-one knot? No.
    # U has length n + p + 2.
    # n is number of control points - 1.
    
    # Let's derive from U shape.
    r_plus_1 = U.shape[0]
    # n + p + 2 = r + 1
    n = r_plus_1 - p - 2
    
    # U[n+1] should be the first 1.0 if clamped
    # Denominators are (1 - U[n]) etc. 
    
    # Note: U is static or dynamic? Passed as argument.
    
    # Helper to get knot at index. JAX arrays can be indexed.
    # U[n] is the knot at index n.
    
    denom_a1 = 1.0 - U[n]
    # safe division
    denom_a1 = jnp.where(denom_a1 == 0, 1.0, denom_a1) # Should not happen for valid B-spline eval at boundary
    
    a_1 = -p / denom_a1
    
    k = p * (p - 1) / denom_a1
    
    denom_b2 = 1.0 - U[n - 1]
    denom_b2 = jnp.where(denom_b2 == 0, 1.0, denom_b2)
    b_2 = 1.0 / denom_b2 * k
    
    P0 = P[:, -1] # The end point
    P2 = P[:, -2] # The second to last point
    
    vec_02 = P2 - P0
    dist_02 = jnp.linalg.norm(vec_02)
    
    cos_alpha = jnp.dot(vec_02, normal) / dist_02
    cos_alpha = jnp.clip(cos_alpha, -1.0, 1.0)
    alpha = jnp.arccos(cos_alpha)
    
    sin_alpha = jnp.sin(alpha)
    term_inside = (b_2 / (a_1**2) / curvature) * dist_02 * sin_alpha
    dist_01 = jnp.sqrt(jnp.abs(term_inside))
    
    P1 = P0 + normal * dist_01
    return P1

# -------------------------------------------------------------------------------------------------------------------- #
# Camberline Construction
# -------------------------------------------------------------------------------------------------------------------- #
def make_camberline_cp(stagger, theta_in, theta_out, chord, dist_in, dist_out, x_in, y_in):
    """
    Construct control points for the camberline B-Spline.
    Returns P: (2, 4) array.
    """
    # Point 0
    x0, y0 = x_in, y_in
    
    # Point 1 (Tangent at LE)
    x1 = x_in + dist_in * jnp.cos(theta_in)
    y1 = y_in + dist_in * jnp.sin(theta_in)
    
    # Point 3 (TE)
    x3 = x_in + chord * jnp.cos(stagger)
    y3 = y_in + chord * jnp.sin(stagger)
    
    # Point 2 (Tangent at TE)
    x2 = x3 - dist_out * jnp.cos(theta_out)
    y2 = y3 - dist_out * jnp.sin(theta_out)
    
    P0 = jnp.array([x0, y0])
    P1 = jnp.array([x1, y1])
    P2 = jnp.array([x2, y2])
    P3 = jnp.array([x3, y3])
    
    return jnp.stack([P0, P1, P2, P3], axis=1)

# -------------------------------------------------------------------------------------------------------------------- #
# Blade Generation
# -------------------------------------------------------------------------------------------------------------------- #
@partial(jax.jit, static_argnames=['N_sample'])
def generate_blade_2d_jax(
    stagger, theta_in, theta_out, 
    radius_in, radius_out, 
    dist_in, dist_out,
    thickness_upper_cp, # Array of middle control points
    thickness_lower_cp, # Array of middle control points
    N_sample
):
    """
    Generate 2D blade section coordinates.
    """
    # 1. Constants and Camberline
    # ---------------------------
    x_in, y_in = 0.0, 0.0
    chord = 1.0 / jnp.cos(stagger)
    
    # Camberline Control Points
    P_camber = make_camberline_cp(stagger, theta_in, theta_out, chord, dist_in, dist_out, x_in, y_in)
    
    # Camberline Spline Specs (Cubic)
    p_camber = 3
    n_camber = 3 # 4 points
    # Knot vector: [0,0,0,0, 1,1,1,1]
    U_camber = jnp.array([0., 0., 0., 0., 1., 1., 1., 1.])
    
    # 2. Thickness Splines (Upper and Lower)
    # --------------------------------------
    # Construct full thickness control points arrays
    # [r_in, t1, t2, ..., t6, r_out]
    
    T_upper_list = [radius_in] + [thickness_upper_cp[i] for i in range(thickness_upper_cp.shape[0])] + [radius_out]
    P_thick_upper = jnp.array(T_upper_list).reshape(1, -1) # (1, n_thick)
    
    T_lower_list = [radius_in] + [thickness_lower_cp[i] for i in range(thickness_lower_cp.shape[0])] + [radius_out]
    P_thick_lower = jnp.array(T_lower_list).reshape(1, -1) # (1, n_thick)
    
    p_thick = 3
    n_thick = P_thick_upper.shape[1] - 1
    # Standard clamped knot vector generator
    # zeros(p+1), linspace(0,1, n-p+2)[1:-1], ones(p+1)
    # n-p+2 points total for linspace. 
    # n=7 (8 points), p=3 -> 7-3+2 = 6 internal points?
    # No, U size is n+p+2.
    # 8 points, p=3 -> U size 12.
    # 4 zeros, 4 ones. 4 internal knots.
    # linspace(0, 1, n - p + 2) includes 0 and 1.
    U_thick = jnp.concatenate([
        jnp.zeros(p_thick),
        jnp.linspace(0, 1, n_thick - p_thick + 2),
        jnp.ones(p_thick)
    ])
    
    # 3. Sampling
    # -----------
    u_sample = jnp.linspace(0, 1, N_sample)
    
    # Evaluate Camberline
    camber_coords = evaluate_bspline_curve_jax(P_camber, p_camber, U_camber, u_sample) # (2, N_sample)
    
    # Evaluate Thickness
    thick_upper_vals = evaluate_bspline_curve_jax(P_thick_upper, p_thick, U_thick, u_sample) # (1, N_sample)
    thick_lower_vals = evaluate_bspline_curve_jax(P_thick_lower, p_thick, U_thick, u_sample) # (1, N_sample)
    
    # Calculate Normals
    # Need derivatives of camberline
    # We can use jax.jacfwd to get derivatives or implement B-Spline derivative manually
    # Since we have evaluate_bspline_curve_jax, we can autodiff it w.r.t u!
    
    # Define a single-point evaluator for autodiff
    def camber_eval_single(u_scalar):
        # We need to reshape P_camber to be compatible if logic changes, 
        # but our generic eval handles scalar u.
        res = evaluate_bspline_curve_jax(P_camber, p_camber, U_camber, jnp.array([u_scalar]))
        return res[:, 0]

    # Vectorized derivative
    camber_deriv_fn = jax.vmap(jax.jacfwd(camber_eval_single))
    dr_sample = camber_deriv_fn(u_sample).T # (2, N_sample)
    
    # Tangent and Normal
    dr_norm = jnp.linalg.norm(dr_sample, axis=0)
    tangent = dr_sample / dr_norm
    # Normal is [-dy, dx]
    # normal_sample = [-tangent[1], tangent[0]]
    normal_sample = jnp.stack([-tangent[1, :], tangent[0, :]], axis=0) # (2, N_sample)
    
    # 4. Construct Surface Control Points (Upper)
    # ---------------------------------------
    # P_surf = camber + normal * thickness
    # Broadcasting (2, N) + (2, N) * (1, N)
    P_upper_init = camber_coords + normal_sample * thick_upper_vals
    
    # Fix ends to camberline
    P_upper_init = P_upper_init.at[:, 0].set(camber_coords[:, 0])
    P_upper_init = P_upper_init.at[:, -1].set(camber_coords[:, -1])
    
    # G2 Continuity Points
    # Need knot vector for the Surface Spline
    # Surface spline has N_sample+2 control points?
    # Original code:
    # N = N_sample
    # n_surf = N + 2 - 1 = N + 1 (so N+2 points)
    n_surf_pts = N_sample + 2
    n_surf = n_surf_pts - 1
    p_surf = 3
    U_surf = jnp.concatenate([
        jnp.zeros(p_surf),
        jnp.linspace(0, 1, n_surf - p_surf + 2),
        jnp.ones(p_surf)
    ])
    
    P1_upper = get_start_G2_control_point_jax(P_upper_init, p_surf, U_surf, normal_sample[:, 0], 1.0/radius_in)
    P2_upper = get_end_G2_control_point_jax(P_upper_init, p_surf, U_surf, normal_sample[:, -1], 1.0/radius_out)
    
    # Concat: [P_start, P1, P_middle, P2, P_end]
    # P_upper_init is (2, N_sample). 
    # Middle points are P_upper_init[:, 1:-1]
    
    P_upper_mid = P_upper_init[:, 1:-1]
    P_upper_start = P_upper_init[:, 0:1]
    P_upper_end = P_upper_init[:, -1:]
    
    # G2 points need reshaping to (2, 1) if not already
    P1_upper = P1_upper.reshape(2, 1)
    P2_upper = P2_upper.reshape(2, 1)
    
    P_upper_final = jnp.concatenate([P_upper_start, P1_upper, P_upper_mid, P2_upper, P_upper_end], axis=1)
    
    # Reverse for CCW parametrization [0, 1]. Original code does P = P[:, ::-1]
    P_upper_final = P_upper_final[:, ::-1]
    
    # 5. Construct Surface Control Points (Lower)
    # ---------------------------------------
    normal_lower = -normal_sample
    P_lower_init = camber_coords + normal_lower * thick_lower_vals
    
    P_lower_init = P_lower_init.at[:, 0].set(camber_coords[:, 0])
    P_lower_init = P_lower_init.at[:, -1].set(camber_coords[:, -1])
    
    P1_lower = get_start_G2_control_point_jax(P_lower_init, p_surf, U_surf, normal_lower[:, 0], 1.0/radius_in)
    P2_lower = get_end_G2_control_point_jax(P_lower_init, p_surf, U_surf, normal_lower[:, -1], 1.0/radius_out)
    
    P1_lower = P1_lower.reshape(2, 1)
    P2_lower = P2_lower.reshape(2, 1)
    
    P_lower_mid = P_lower_init[:, 1:-1]
    P_lower_start = P_lower_init[:, 0:1]
    P_lower_end = P_lower_init[:, -1:]
    
    P_lower_final = jnp.concatenate([P_lower_start, P1_lower, P_lower_mid, P2_lower, P_lower_end], axis=1)
    
    # P_lower is not reversed in original code?
    # "Concatenate all the control points"
    # "Get the B-Spline curve object"
    # No reverse mentioned for lower side in original code snippet viewed, but typically lower side is CW, upper CCW?
    # The original implementation concatenates them at the end.
    
    # 6. Evaluate Surface Coordinates
    # -------------------------------
    # We want to return a grid of coordinates.
    # Typically this function generates the section which is then interpolated.
    # But wait, Blade3D needs coordinates at specific u.
    # The 2D blade object's `get_section_coordinates(u)` matches u [0, 0.5] to Lower and [0.5, 1.0] to Upper.
    # Correction: Upper is [0, 0.5] reversed?
    # Original code:
    # u_lower = u[0..0.5] mapped to [0, 1]
    # u_upper = u[0.5..1] mapped to [0, 1]
    # upper coords = get_upper(u_upper)
    # lower coords = get_lower(u_lower)
    # concat lower, upper.
    
    return P_upper_final, P_lower_final, U_surf, p_surf

