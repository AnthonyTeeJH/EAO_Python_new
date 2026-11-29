import sys
import os
# Dynamically append the project root path so modules like 'src' can be found
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluators.evaluator import Evaluator
import matplotlib.pyplot as plt
from src.problem_template.comp_problem import Com_Problem
from src.solver_template.EA_self_adaptive_framework import Solver
from src.models.solver_chromosome import SolverChromosome
from src.models.problem_chromosome import ProblemChromosome

print("test")
config = {'sel_num': 5, 'dim': 10, 'lb': -5, 'ub': 5}
problem_chrom = ProblemChromosome(config)
solver_chrom = SolverChromosome(config)


problem = Com_Problem(
        problem_chrom.gene,
        problem_chrom.config.get('sel_num', 5),
        problem_chrom.config.get('dim', 10),
        problem_chrom.config.get('lb', -5),
        problem_chrom.config.get('ub', 5)
    )
# Fetch parsed solver gene to ensure integer mapping for dict lookups
safe_solver_gene = solver_chrom.get_parsed_gene()
print(safe_solver_gene)
safe_solver_gene = [2, 3, 1, 2, 1, 5, 2, 1, 1, 1, 2]

    # Run solver once
solver = Solver(
        safe_solver_gene,
        problem_chrom.config.get('dim', 10),
        problem_chrom.config.get('lb', -5),
        problem_chrom.config.get('ub', 5)
)

best_fitness, evals, max_obj = solver.optimize(problem, display=True)

print(f"\nOptimization Finished. Best fitness: {best_fitness:.4f}")

# Plot anytime behavior
history = solver.best_fitness_history
plt.figure(figsize=(10, 6))
plt.plot(range(len(history)), history, marker='o', markersize=4, linestyle='-', linewidth=2)
plt.title("Solver Anytime Behavior (Convergence Curve)")
plt.xlabel("Generation")
plt.ylabel("Best Fitness (Objective Value)")
plt.grid(True)
plt.tight_layout()
plt.savefig("anytime_behavior.png", dpi=300)
print("Saved anytime behavior plot to 'anytime_behavior.png'.")