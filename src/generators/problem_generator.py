# src/generators/problem_generator.py
# Genetic Algorithm agent to evolve problem chromosomes

import copy
from typing import List
from .base_generator import BaseGenerator
from src.models.problem_chromosome import ProblemChromosome
from src.models.cmop_problem_chromosome import CMOPProblemChromosome
from src.operators.selection import select_parents, select_survivors
from src.operators.crossover import crossover
from src.operators.mutation import mutate

class ProblemGenerator(BaseGenerator):
    """
    GA Agent specialized for evolving problem instances that challenge solvers.
    """
    def _chromosome_class(self):
        if self.config.get('template') == 'cmop':
            return CMOPProblemChromosome
        return ProblemChromosome

    def initialize_population(self):
        """Create initial problem population."""
        chromosome_class = self._chromosome_class()
        self.population = [
            chromosome_class(self.config)
            for _ in range(self.config['pop_size'])
        ]
        self.evaluator.evaluate_problem_population(self.population)
        self.best_solution = copy.deepcopy(max(self.population, key=lambda c: c.fitness))

    def evolve(self):
        """Perform one generation of selection, crossover, mutation, evaluation."""
        # Parent selection
        parents = select_parents(self.population, self.config, maximize=True)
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
        self.evaluator.evaluate_problem_population(candidates)

        # Survivor selection
        # Stable fitness sorting keeps offspring first when fitness ties.
        self.population = select_survivors(offspring + self.population, self.config, maximize=True)
        # Update best solution
        current_best = self.population[0]
        if current_best.fitness >= self.best_solution.fitness:
            # For problems higher fitness (more difficult) is better.
            self.best_solution = copy.deepcopy(current_best)
