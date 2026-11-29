import sys
import os
import numpy as np

# Dynamically append the project root path so modules like 'src' can be found
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.problem_template.comp_problem import Com_Problem
from src.models.problem_chromosome import ProblemChromosome

print("=== Starting Extreme Cases Fuzzing ===")

config = {'sel_num': 5, 'dim': 10, 'lb': -5, 'ub': 5}

for i in range(100):
    # Generate random problem setup (simulating an adversarial evolution step)
    prob_chrom = ProblemChromosome(config)
    prob = Com_Problem(prob_chrom.get_parsed_gene(), 5, 10, -5, 5)
    
    # 1. Test normal random inputs inside bounded area (Dense sampling)
    for j in range(100):
        x = np.random.uniform(-5, 5, 10)
        try:
            val = prob.test(x)
            if np.isnan(val) or np.isinf(val):
                print(f"FAILED: Math Explosion (NaN or Inf) detected at prob {i}, x={x}, val={val}")
                sys.exit(1)
        except Exception as e:
            print(f"FAILED: Crash at prob {i}, x={x}: {e}")
            sys.exit(1)
            
    # 2. Test exact extreme boundaries
    bounds = [
        np.array([-5.0] * 10),
        np.array([5.0] * 10),
        np.zeros(10),
        np.array([-5.0, 5.0, 0, -5, 5, 0, -5, 5, 0, 0])
    ]
    for b in bounds:
        try:
            val = prob.test(b)
            if np.isnan(val) or np.isinf(val):
                 print(f"FAILED: Boundary Explosion at prob {i}: val={val}")
                 sys.exit(1)
        except Exception as e:
            print(f"FAILED: Boundary crash at prob {i}: {e}")
            sys.exit(1)
            
    # 3. Test intentionally out-of-bounds inputs to ensure safety traps trigger correctly
    out_bounds = [
        np.array([-5.0001] * 10),
        np.array([5.0001] * 10),
        np.array([100.0] * 10)
    ]
    for ob in out_bounds:
        try:
            val = prob.test(ob)
            print(f"FAILED: Out-of-bounds input did NOT trigger ValueError! x={ob}")
            sys.exit(1)
        except ValueError:
            pass # Expected behavior
        except Exception as e:
            print(f"FAILED: Out-of-bounds input triggered WRONG error type: {e}")
            sys.exit(1)

print("Fuzzing Passed! 100 randomly generated extreme Problem Chromosomes tested.")
print("Over 10,000 extreme edge-case Solver evaluations produced ZERO NaN, Inf or math crashes.")
print("Out-of-bounds safety traps also fired perfectly.")
