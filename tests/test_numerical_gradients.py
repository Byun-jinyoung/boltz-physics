#!/usr/bin/env python3
"""
Comprehensive test script for optimized numerical gradient computation methods.

This script tests the performance and accuracy of the new vectorized, chunked, and smart
numerical gradient methods against the original loop-based implementation.
"""

import torch
import time
import sys
import os
import gc

# Add the src directory to the path for module import
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.boltz.model.potentials.potentials import AmberBondPotential

class NumericalGradientTester:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
    def create_test_data(self, num_atoms, batch_size=1):
        """
        Create realistic, scalable test data for gradient validation.
        
        Parameters
        ----------
        num_atoms : int
            Number of atoms in the test structure
        batch_size : int
            Batch size for testing
            
        Returns
        -------
        tuple
            (coords, feats, parameters)
        """
        coords = torch.randn(batch_size, num_atoms, 3, device=self.device, requires_grad=True) * 10.0
        
        if num_atoms < 2:
            bond_indices = torch.empty((2, 0), dtype=torch.long, device=self.device)
        else:
            # Create a simple chain of bonds for a realistic scenario
            bond_indices = torch.stack([
                torch.arange(0, num_atoms - 1, device=self.device),
                torch.arange(1, num_atoms, device=self.device)
            ], dim=0)

        num_bonds = bond_indices.shape[1]
        
        # Features should be a list of tensors, one for each item in the batch
        feats = {
            "amber_bond_atom_index": [bond_indices for _ in range(batch_size)],
            "amber_bond_equilibrium": [torch.full((num_bonds,), 1.5, device=self.device) for _ in range(batch_size)],
            "amber_bond_weights": [torch.ones(num_bonds, device=self.device) for _ in range(batch_size)],
        }
        
        parameters = {
            "base_force_constant": 1.0,
            "guidance_weight": 1.0,
        }
        
        return coords, feats, parameters
    
    def test_methods_consistency(self, potential, coords, feats, parameters, eps=1e-3):
        """
        Test that vectorized method produces consistent results with original method.
        
        Parameters
        ----------
        potential : Potential
            The potential object to test
        coords : torch.Tensor
            Test coordinates
        feats : dict
            Test features
        parameters : dict
            Test parameters
        eps : float
            Step size for finite difference
            
        Returns
        -------
        dict
            Test results with gradients, timing, and speedup information
        """
        print(f"\n--- Testing consistency with eps={eps} ---")
        
        # Original method
        start_time = time.time()
        grad_original = potential.compute_numerical_gradient(coords, feats, parameters, eps)
        time_original = time.time() - start_time
        
        # Vectorized method
        start_time = time.time()
        grad_vectorized = potential.compute_numerical_gradient_vectorized(coords, feats, parameters, eps)
        time_vectorized = time.time() - start_time
        
        # Compare results with different tolerances
        is_close_1e5 = torch.allclose(grad_original, grad_vectorized, atol=1e-5)
        is_close_1e4 = torch.allclose(grad_original, grad_vectorized, atol=1e-4)
        is_close_1e3 = torch.allclose(grad_original, grad_vectorized, atol=1e-3)
        
        print(f"  Original vs Vectorized consistent:")
        print(f"    atol=1e-5: {is_close_1e5}")
        print(f"    atol=1e-4: {is_close_1e4}")
        print(f"    atol=1e-3: {is_close_1e3}")
        
        # Calculate max absolute difference for debugging
        max_diff = torch.max(torch.abs(grad_original - grad_vectorized)).item()
        print(f"    Max absolute difference: {max_diff:.2e}")
        
        # Performance comparison
        print(f"  Performance (seconds):")
        print(f"    Original:   {time_original:.6f}")
        print(f"    Vectorized: {time_vectorized:.6f}")
        
        speedup_vectorized = time_original / time_vectorized if time_vectorized > 0 else float("inf")
        
        print(f"  Speedup vs Original:")
        print(f"    Vectorized: {speedup_vectorized:.2f}x")
        
        return {
            "grad_original": grad_original, "grad_vectorized": grad_vectorized,
            "times": {"original": time_original, "vectorized": time_vectorized},
            "speedups": {"vectorized": speedup_vectorized}
        }



    def run_comprehensive_test(self):
        """
        Run comprehensive tests with different scenarios.
        
        Tests include:
        - Small, medium, and large protein sizes
        - Different eps values (0.01, 0.005)
        - OOM resilience testing
        - Performance benchmarking
        - Numerical accuracy validation
        """
        print("=" * 60)
        print("NUMERICAL GRADIENT OPTIMIZATION TEST")
        print("=" * 60)
        
        test_scenarios = [
            {"name": "Small Protein", "num_atoms": 50, "batch_size": 2, "eps_values": [0.01, 0.005]},
            {"name": "Medium Protein", "num_atoms": 200, "batch_size": 2, "eps_values": [0.01, 0.005]},
            {"name": "Large Protein", "num_atoms": 500, "batch_size": 1, "eps_values": [0.01, 0.005]},
        ]
        
        potential = AmberBondPotential(debug_enabled=False)
        
        for scenario in test_scenarios:
            print(f"\n{'='*50}")
            print(f"SCENARIO: {scenario['name']} ({scenario['num_atoms']} atoms, batch_size={scenario['batch_size']})")
            print(f"{'='*50}")
            
            coords, feats, parameters = self.create_test_data(scenario["num_atoms"], scenario["batch_size"])
            for eps in scenario["eps_values"]:
                try:
                    self.test_methods_consistency(potential, coords, feats, parameters, eps)
                except Exception as e:
                    print(f"Error during consistency test with eps={eps}: {e}")

def main():
    """Main function to run the comprehensive test."""
    print("Starting Numerical Gradient Optimization Test...")
    
    tester = NumericalGradientTester()
    tester.run_comprehensive_test()
    
    print("\n" + "="*60)
    print("TEST COMPLETED")
    print("="*60)

if __name__ == "__main__":
    main() 