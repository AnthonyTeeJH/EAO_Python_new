# src/models/moead_solver_chromosome.py
# Hyperheuristic chromosome for MOEA/D solver configurations.

import random
from .base_chromosome import BaseChromosome

PARENT_SELECT_OP_NUM = 2
XOVER_OP_NUM = 2
MUTATE_OP_NUM = 2
REPLACEMENT_OP_NUM = 2
POP_SIZE_NUM = 5
OFFSPRING_SIZE_NUM = 3
XOVER_RATE_NUM = 6
MUTATE_RATE_NUM = 6
TOURNAMENT_SIZE_NUM = 6
XOVER_ALPHA_NUM = 5
MUTATE_SIGMA_NUM = 5
CONSTRAINT_HANDLING_NUM = 2


class MOEADSolverChromosome(BaseChromosome):
    """
    Chromosome representing a MOEA/D configuration:
    (o_s, o_c, o_m, o_r, mu, lambda, p_c, p_m, k, alpha, sigma, eta)
    """
    solver_template = "moead"

    def __init__(self, config: dict):
        super().__init__(config)
        self.gene = [
            random.randint(0, PARENT_SELECT_OP_NUM),
            random.randint(1, XOVER_OP_NUM),
            random.randint(1, MUTATE_OP_NUM),
            random.randint(0, REPLACEMENT_OP_NUM),
            random.randint(1, POP_SIZE_NUM),
            random.randint(1, OFFSPRING_SIZE_NUM),
            random.randint(1, XOVER_RATE_NUM),
            random.randint(1, MUTATE_RATE_NUM),
            random.randint(1, TOURNAMENT_SIZE_NUM),
            random.randint(1, XOVER_ALPHA_NUM),
            random.randint(1, MUTATE_SIGMA_NUM),
            random.randint(0, CONSTRAINT_HANDLING_NUM),
        ]

    def get_parsed_gene(self):
        bounds = [
            (0, PARENT_SELECT_OP_NUM),
            (1, XOVER_OP_NUM),
            (1, MUTATE_OP_NUM),
            (0, REPLACEMENT_OP_NUM),
            (1, POP_SIZE_NUM),
            (1, OFFSPRING_SIZE_NUM),
            (1, XOVER_RATE_NUM),
            (1, MUTATE_RATE_NUM),
            (1, TOURNAMENT_SIZE_NUM),
            (1, XOVER_ALPHA_NUM),
            (1, MUTATE_SIGMA_NUM),
            (0, CONSTRAINT_HANDLING_NUM),
        ]
        parsed = []
        for val, (low, high) in zip(self.gene, bounds):
            parsed.append(max(low, min(high, int(round(val)))))
        return parsed

    def crossover(self, other, config):
        rate = config.get('crossover_rate', 0.9)
        child1 = self.__class__(self.config)
        child2 = self.__class__(self.config)

        if random.random() < rate:
            for i in range(len(self.gene)):
                if random.random() <= 0.5:
                    child1.gene[i] = self.gene[i]
                    child2.gene[i] = other.gene[i]
                else:
                    child1.gene[i] = other.gene[i]
                    child2.gene[i] = self.gene[i]
        else:
            child1.gene = self.gene[:]
            child2.gene = other.gene[:]

        return child1, child2

    def mutate(self, config):
        rate = config.get('mutation_rate', 0.1)
        bounds = [
            (0, PARENT_SELECT_OP_NUM),
            (1, XOVER_OP_NUM),
            (1, MUTATE_OP_NUM),
            (0, REPLACEMENT_OP_NUM),
            (1, POP_SIZE_NUM),
            (1, OFFSPRING_SIZE_NUM),
            (1, XOVER_RATE_NUM),
            (1, MUTATE_RATE_NUM),
            (1, TOURNAMENT_SIZE_NUM),
            (1, XOVER_ALPHA_NUM),
            (1, MUTATE_SIGMA_NUM),
            (0, CONSTRAINT_HANDLING_NUM),
        ]
        for i, (low, high) in enumerate(bounds):
            if random.random() <= rate:
                self.gene[i] = random.randint(low, high)
        return self
