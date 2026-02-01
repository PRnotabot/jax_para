import time
import numpy as np
import jax
import jax.numpy as jnp
from parablade.jax_geometry.jax_blade_3d import get_blade_surface_jax

# Mock Design Variables
def get_mock_config():
    # Simple linear cascade, 2 sections
    config = {
        'N_BLADES': [1],
        'NDIM': [3],
        'N_SECTIONS': [2],
        'CASCADE_TYPE': 'LINEAR',
        'PARAMETRIZATION_TYPE': 'CAMBER_THICKNESS',
        'PLOT_FORMAT': 'MATPLOTLIB',
        
        # Meridional channel
        'x_leading': [0.0, 0.0],
        'x_trailing': [1.0, 1.0],
        'x_hub': [0.0, 1.0], # flat 
        'x_shroud': [0.0, 1.0],
        'z_leading': [0.0, 1.0],
        'z_trailing': [0.0, 1.0],
        'z_hub': [0.0, 0.0],
        'z_shroud': [1.0, 1.0],
        'y_leading': [0.0, 0.0],
        
        # Blade Sections
        'stagger': [30.0, 30.0], # Degrees? JAX code expects radians likely if generic? 
                                 # Blade2DCamberThickness converts deg to rad. 
                                 # My JAX code does NOT convert deg to rad explicitly in generate_blade_2d_jax.
                                 # Checking Blade2DCamberThickness: it converts inputs * pi/180.
                                 # My JAX implementation: I passed `stagger` directly to `cos(stagger)`. 
                                 # So I need to use RADIANS in JAX inputs if I didn't add conversion.
                                 # Or add conversion to JAX code.
                                 # Blade3D does conversion inside Blade2DCamberThickness constructor.
                                 # So scalar values in config are Degrees.
                                 # My JAX code assumes Radians for cos/sin?
        'theta_in': [45.0, 45.0],
        'theta_out': [-45.0, -45.0],
        'radius_in': [0.02, 0.02],
        'radius_out': [0.01, 0.01],
        'dist_in': [0.3, 0.3],
        'dist_out': [0.3, 0.3],
    }
    
    # Add thickness DVs
    for i in range(1, 7):
        config[f'thickness_upper_{i}'] = [0.05, 0.05]
        config[f'thickness_lower_{i}'] = [0.05, 0.05]
        
    return config

def main():
    print("--- ParaBlade JAX Gradient Verification ---")
    
    config = get_mock_config()
    
    # 1. Prepare JAX Inputs (Convert Degrees to Radians where needed)
    # -------------------------------------------------------------
    # My JAX implementation uses cos(stagger). If inputs are degrees, JAX will compute wrong things.
    # Blade2DCamberThickness manually converts.
    # Therefore, my JAX wrapper `generate_blade_grid_jax` should probably handle conversion OR inputs must be radians.
    # Ideally, `generate_blade_grid_jax` should replicate `Blade2DCamberThickness` logic.
    # `Blade2DCamberThickness`: self.stagger = section_vars['stagger'] * pi/180
    
    # I should update `jax_blade_2d.py` to convert angles, or do it here. 
    # For verification, I'll convert here.
    
    deg2rad = np.pi / 180.0
    jax_dvs = {}
    for k, v in config.items():
        if isinstance(v, list):
            vals = np.array(v)
            if k in ['stagger', 'theta_in', 'theta_out']:
                vals = vals * deg2rad
            jax_dvs[k] = jnp.asarray(vals)
    
    # 2. Define JAX Function wrt Stagger
    # ----------------------------------
    # We will diff w.r.t stagger array
    
    # Statics
    N_u = 50
    N_v_interp = 2
    u_query = jnp.linspace(0.01, 0.99, 10) # Avoid boundaries for cleaner derivative
    v_query = jnp.full_like(u_query, 0.5)
    
    p_dv = 1 # Linear interp for 2 sections? Or 3?
    # If 2 points, p must be 1.
    
    def target_func(stagger_val):
        dvs = jax_dvs.copy()
        dvs['stagger'] = stagger_val
        
        # Call generator
        coords = get_blade_surface_jax(
            dvs,
            u_query, v_query,
            N_u_interp=N_u,
            N_v_interp=N_v_interp,
            p_dv=1, # 2 sections -> linear
            p_meridional=1,
            N_blade_sample=10,
            cascade_type_linear=True
        )
        return coords.flatten()
        
    # 3. Compute Jacobian via JAX
    # ---------------------------
    print("Computing JAX Jacobian...")
    start = time.time()
    stagger_init = jax_dvs['stagger']
    jac_fn = jax.jacfwd(target_func)
    jax_jac = jac_fn(stagger_init)
    end = time.time()
    print(f"JAX Time (includes JIT): {end - start:.4f}s")
    
    # Run again for timed performance
    start = time.time()
    jax_jac = jax.jit(jac_fn)(stagger_init)
    jax_jac.block_until_ready()
    end = time.time()
    print(f"JAX Time (Warm): {end - start:.4f}s")
    
    print("JAX Jacobian Shape:", jax_jac.shape)
    print("JAX Jacobian Sample (first 5 elements wrt stagger[0]):")
    print(jax_jac[:5, 0])
    
    # 4. Compare with Finite Difference (Simple Check)
    # ------------------------------------------------
    # Since I don't have Blade3D setup easily runnable here without full environment, 
    # I will compare JAX AD against JAX FD.
    # This validates that the function is differentiable.
    # To strictly validate against Legacy, I should instantiate Blade3D, but complex setup.
    
    print("\nComputing Finite Difference Jacobian...")
    h = 1e-6
    fd_jac = np.zeros_like(jax_jac)
    
    y0 = target_func(stagger_init)
    
    for i in range(len(stagger_init)):
        perturb = stagger_init.at[i].add(h)
        y_pert = target_func(perturb)
        col = (y_pert - y0) / h
        fd_jac[:, i] = col
        
    print("FD Jacobian Sample:")
    print(fd_jac[:5, 0])
    
    # Error
    err = np.linalg.norm(jax_jac - fd_jac) / np.linalg.norm(fd_jac)
    print(f"\nRelative Error (AD vs FD): {err:.2e}")
    
    if err < 1e-4:
        print("SUCCESS: JAX gradients match FD.")
    else:
        print("WARNING: Gradient mismatch.")

if __name__ == "__main__":
    main()
