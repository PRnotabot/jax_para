#!/usr/bin/env python
"""
Test script for ParaBlade MPhys camberline component.

This demonstrates the minimal OpenMDAO integration using
only the camberline functionality.
"""

import numpy as np

# Check if openmdao is available
try:
    import openmdao.api as om
except ImportError:
    print("OpenMDAO not installed. Install with: pip install openmdao")
    exit(1)

# Import ParaBlade camberline component
from parablade.mphys.geometry import CamberlineComponent


def main():
    """Run camberline test case."""
    print("=" * 60)
    print("ParaBlade OpenMDAO Camberline Test")
    print("=" * 60)

    # Create an OpenMDAO problem
    prob = om.Problem()

    # Add the camberline component
    prob.model.add_subsystem(
        'camberline',
        CamberlineComponent(n_points=100),
        promotes_inputs=['*'],
        promotes_outputs=['*'],
    )

    # Setup the problem
    prob.setup()

    # Set design variables
    prob.set_val('stagger', 15.0, units='deg')
    prob.set_val('theta_in', 50.0, units='deg')
    prob.set_val('theta_out', -55.0, units='deg')
    prob.set_val('dist_in', 0.35)
    prob.set_val('dist_out', 0.30)

    # Run the model
    print("\nRunning model with:")
    print(f"  stagger   = {prob.get_val('stagger')[0]:.1f} deg")
    print(f"  theta_in  = {prob.get_val('theta_in')[0]:.1f} deg")
    print(f"  theta_out = {prob.get_val('theta_out')[0]:.1f} deg")
    print(f"  dist_in   = {prob.get_val('dist_in')[0]:.2f}")
    print(f"  dist_out  = {prob.get_val('dist_out')[0]:.2f}")

    prob.run_model()

    # Get outputs
    camberline_x = prob.get_val('camberline_x')
    camberline_y = prob.get_val('camberline_y')

    print("\nResults:")
    print(f"  Camberline points: {len(camberline_x)}")
    print(f"  X range: [{camberline_x.min():.4f}, {camberline_x.max():.4f}]")
    print(f"  Y range: [{camberline_y.min():.4f}, {camberline_y.max():.4f}]")

    # Verify by comparing with direct ParaBlade call
    print("\n" + "-" * 40)
    print("Verification against direct ParaBlade call:")
    print("-" * 40)

    from parablade.blade_2D_camber_thickness import Blade2DCamberThickness

    section_vars = {
        'stagger': np.array([15.0]),
        'theta_in': np.array([50.0]),
        'theta_out': np.array([-55.0]),
        'dist_in': np.array([0.35]),
        'dist_out': np.array([0.30]),
        'radius_in': np.array([0.02]),
        'radius_out': np.array([0.01]),
    }
    for i in range(1, 7):
        section_vars[f'thickness_upper_{i}'] = np.array([0.05])
        section_vars[f'thickness_lower_{i}'] = np.array([0.05])

    blade = Blade2DCamberThickness(section_vars)
    u = np.linspace(0.0, 1.0, 100)
    direct_coords = blade.get_camberline_coordinates(u)

    x_error = np.max(np.abs(camberline_x - np.real(direct_coords[0, :])))
    y_error = np.max(np.abs(camberline_y - np.real(direct_coords[1, :])))

    print(f"  Max X error: {x_error:.2e}")
    print(f"  Max Y error: {y_error:.2e}")

    if x_error < 1e-10 and y_error < 1e-10:
        print("\n✓ PASSED: OpenMDAO wrapper matches direct ParaBlade call")
    else:
        print("\n✗ FAILED: Mismatch between wrapper and direct call")

    # Optional: plot if matplotlib available
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(camberline_x, camberline_y, 'b-', linewidth=2, label='OpenMDAO wrapper')
        ax.plot(np.real(direct_coords[0, :]), np.real(direct_coords[1, :]),
                'r--', linewidth=1.5, label='Direct ParaBlade')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_title('Camberline Comparison')
        ax.legend()
        ax.axis('equal')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('camberline_test.png', dpi=150)
        print(f"\nPlot saved to: camberline_test.png")
    except ImportError:
        print("\n(matplotlib not available, skipping plot)")

    print("\n" + "=" * 60)
    print("Test completed successfully!")
    print("=" * 60)


if __name__ == '__main__':
    main()
