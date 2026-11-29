# src/generators/solver_generator.py
# Genetic Algorithm agent to optimize solver chromosomes

import copy
from typing import List
from .base_generator import BaseGenerator
from src.models.solver_chromosome import SolverChromosome
from src.models.moead_solver_chromosome import MOEADSolverChromosome
from src.operators.selection import select_parents, select_survivors
from src.operators.crossover import crossover
from src.operators.mutation import mutate

class SolverGenerator(BaseGenerator):
    """
    GA Agent specialized for evolving solver hyper-parameters.
    """
    def _chromosome_class(self):
        if self.config.get('template') == 'moead':
            return MOEADSolverChromosome
        return SolverChromosome

    def initialize_population(self):
        """Create initial solver population."""
        chromosome_class = self._chromosome_class()
        self.population = [
            chromosome_class(self.config)
            for _ in range(self.config['pop_size'])
        ]
        self.evaluator.evaluate_solver_population(self.population)
        self.best_solution = copy.deepcopy(min(self.population, key=lambda c: c.fitness))

    def evolve(self):
        """Perform one generation of selection, crossover, mutation, evaluation."""
        # Parent selection
        parents = select_parents(self.population, self.config)

        # Generate offspring
        offspring = []
        for p1, p2 in parents:
            c1, c2 = crossover(p1, p2, self.config)
            offspring.extend([c1, c2])

        # Mutation
        for child in offspring:
            mutate(child, self.config)

        # Evaluate all candidates
        candidates = self.population + offspring
        self.evaluator.evaluate_solver_population(candidates)
        
        # Survivor selection
        # Stable fitness sorting keeps offspring first when fitness ties.
        self.population = select_survivors(offspring + self.population, self.config)
        
        # Update best solution
        current_best = self.population[0]
        if current_best.fitness <= self.best_solution.fitness:
            self.best_solution = copy.deepcopy(current_best)
