import jax
import jax.numpy as jnp
from functools import partial

# -------------------------------------------------------------------------------------------------------------------- #
# JAX-compatible B-Spline basis functions
# -------------------------------------------------------------------------------------------------------------------- #
@partial(jax.jit, static_argnames=['n', 'p'])
def get_basis_polynomials_jax(n, p, U, u):
    """
    Evaluate the n-th B-Spline basis polynomials of degree p for the input parameter u using JAX.
    
    Parameters
    ----------
    n : int
        Number of basis polynomials (static)
    p : int
        Degree of the basis polynomials (static)
    U : jnp.ndarray
        Knot vector
    u : jnp.ndarray
        Parameter values to evaluate at
        
    Returns
    -------
    N : jnp.ndarray
        Basis polynomials evaluated at u. Shape (m, Nu) where m is the number of basis functions.
    """
    Nu = u.size
    m = n + p + 1
    
    # Initialize the array of basis polynomials
    # We use a list to store rows initially since JAX arrays are immutable
    # and we need to update rows iteratively
    N_rows = []
    
    # First step of recursion (p=0)
    for i in range(m):
        # N[i, :] = 1.0 if U[i] <= u < U[i+1] else 0.0
        # Special case for u=1 at the end
        val = 1.0 * (u >= U[i]) * (u < U[i+1]) + 1.0 * ((u == 1.0) & (i == n))
        N_rows.append(val)
    
    N = jnp.stack(N_rows)
    
    # Recursion steps
    current_p = 1
    current_m = m
    
    # We need to unroll the recursion loop because the shape of N changes in each iteration
    # Since p is small (usually <= 3), this is efficient and JIT-friendly
    for _ in range(p):
        current_m = current_m - 1
        N_new_rows = []
        
        for i in range(current_m):
            # First term
            denom1 = U[i + current_p] - U[i]
            # Avoid division by zero (using where is safer for gradients than pure logical indexing)
            # However, standard B-spline algo handles 0/0=0 convention
            safe_denom1 = jnp.where(denom1 == 0, 1.0, denom1)
            term1 = (u - U[i]) / safe_denom1 * N[i, :]
            term1 = jnp.where(denom1 == 0, 0.0, term1)
            
            # Second term
            denom2 = U[i + current_p + 1] - U[i + 1]
            safe_denom2 = jnp.where(denom2 == 0, 1.0, denom2)
            term2 = (U[i + current_p + 1] - u) / safe_denom2 * N[i + 1, :]
            term2 = jnp.where(denom2 == 0, 0.0, term2)
            
            N_new_rows.append(term1 + term2)
        
        N = jnp.stack(N_new_rows)
        current_p += 1
        
    return N

# -------------------------------------------------------------------------------------------------------------------- #
# JAX-compatible B-Spline Curve Evaluation
# -------------------------------------------------------------------------------------------------------------------- #
@partial(jax.jit, static_argnames=['p'])
def evaluate_bspline_curve_jax(P, p, U, u):
    """
    Evaluate B-Spline curve coordinates using JAX.
    
    Parameters
    ----------
    P : jnp.ndarray
        Control points, shape (ndim, n+1)
    p : int
        Degree (static)
    U : jnp.ndarray
        Knot vector
    u : jnp.ndarray
        Parameter values
        
    Returns
    -------
    C : jnp.ndarray
        Curve coordinates, shape (ndim, Nu)
    """
    n = P.shape[1] - 1
    
    # Compute basis polynomials
    N_basis = get_basis_polynomials_jax(n, p, U, u)
    
    # Matrix multiplication: (ndim, n+1) @ (n+1, Nu) -> (ndim, Nu)
    C = jnp.dot(P, N_basis)
    
    return C

# -------------------------------------------------------------------------------------------------------------------- #
# JAX-compatible B-Spline Surface Evaluation
# -------------------------------------------------------------------------------------------------------------------- #
@partial(jax.jit, static_argnames=['p', 'q'])
def evaluate_bspline_surface_jax(P, p, q, U, V, u, v):
    """
    Evaluate B-Spline surface coordinates using JAX.
    
    Parameters
    ----------
    P : jnp.ndarray
        Control points, shape (ndim, n+1, m+1)
    p : int
        Degree u (static)
    q : int
        Degree v (static)
    U : jnp.ndarray
        Knot vector u
    V : jnp.ndarray
        Knot vector v
    u : jnp.ndarray
        Parameter values u
    v : jnp.ndarray
        Parameter values v
        
    Returns
    -------
    S : jnp.ndarray
        Surface coordinates, shape (ndim, N)
    """
    n_dim, nn, mm = P.shape
    n = nn - 1
    m = mm - 1
    
    N_basis_u = get_basis_polynomials_jax(n, p, U, u) # (n+1, N)
    N_basis_v = get_basis_polynomials_jax(m, q, V, v) # (m+1, N)
    
    # Tensor contraction
    # P: (ndim, n+1, m+1)
    # N_basis_v: (m+1, N)
    # A = P . N_basis_v -> (ndim, n+1, N)
    A = jnp.tensordot(P, N_basis_v, axes=([2], [0]))  
    
    # B = N_basis_u broadcasted
    # We want sum over axis 1 (n+1) of A * B
    # A: (ndim, n+1, N)
    # N_basis_u: (n+1, N)
    # Result: (ndim, N)
    
    S = jnp.einsum('ijk,jk->ik', A, N_basis_u)
    
    return S

# -------------------------------------------------------------------------------------------------------------------- #
# JAX-compatible Bilinear Interpolation
# -------------------------------------------------------------------------------------------------------------------- #
@partial(jax.jit, static_argnames=['Nx', 'Ny'])
def bilinear_interpolation_jax(x_grid, y_grid, f_grid, xq, yq, Nx, Ny):
    """
    Bilinear interpolation using JAX.
    Assumes regular grid.
    
    Parameters
    ----------
    x_grid : jnp.ndarray
        1D array of x coordinates of the grid
    y_grid : jnp.ndarray
        1D array of y coordinates of the grid
    f_grid : jnp.ndarray
        2D array of function values on the grid (Nx, Ny)
    xq : jnp.ndarray
        Query x coordinates
    yq : jnp.ndarray
        Query y coordinates
    Nx, Ny : int
        Grid dimensions (static)
    """
    
    # Find indices
    # i = floor((xq - x0) / (xn - x0) * (Nx - 1))
    i = jnp.floor((xq - x_grid[0]) / (x_grid[-1] - x_grid[0]) * (Nx - 1)).astype(int)
    j = jnp.floor((yq - y_grid[0]) / (y_grid[-1] - y_grid[0]) * (Ny - 1)).astype(int)
    
    # Clamp indices
    i = jnp.clip(i, 0, Nx - 2)
    j = jnp.clip(j, 0, Ny - 2)
    
    # Normalized coordinates within the cell
    u = (xq - x_grid[i]) / (x_grid[i+1] - x_grid[i])
    v = (yq - y_grid[j]) / (y_grid[j+1] - y_grid[j])
    
    # Gather values
    # JAX indexing with arrays works like NumPy advanced indexing
    f00 = f_grid[i, j]
    f10 = f_grid[i+1, j]
    f01 = f_grid[i, j+1]
    f11 = f_grid[i+1, j+1]
    
    # Interpolate
    val = (1 - u) * (1 - v) * f00 + \
          u * (1 - v) * f10 + \
          u * v * f11 + \
          (1 - u) * v * f01
          
    return val

# -------------------------------------------------------------------------------------------------------------------- #
# JAX-compatible Transfinite Interpolation
# -------------------------------------------------------------------------------------------------------------------- #
@jax.jit
def transfinite_interpolation_jax(C1, C2, C3, C4, P12, P23, P34, P41, u, v):
    """
    Transfinite interpolation (Coons patch) using JAX.
    
    Parameters
    ----------
    C1, C3 : jnp.ndarray
        West/East boundary curves evaluated at v, shape (ndim, N)
    C2, C4 : jnp.ndarray
        South/North boundary curves evaluated at u, shape (ndim, N)
    P12, P23, P34, P41 : jnp.ndarray
        Corner points, shape (ndim, 1) or (ndim, N) broadcasted
    u, v : jnp.ndarray
        Parameters, shape (N,)
        
    Returns
    -------
    S : jnp.ndarray
        Surface coordinates, shape (ndim, N)
    """
    # Linear interpolation in v between C1 and C3
    term_1a = (1 - u) * C1 + u * C3
    
    # Linear interpolation in u between C2 and C4
    term_1b = (1 - v) * C2 + v * C4
    
    # Bilinear interpolation of corners
    term_2 = (1 - u) * (1 - v) * P12 + \
             u * v * P34 + \
             (1 - u) * v * P41 + \
             u * (1 - v) * P23
             
    S = term_1a + term_1b - term_2
    return S
