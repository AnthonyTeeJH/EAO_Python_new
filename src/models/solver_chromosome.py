# src/models/solver_chromosome.py
# Concrete chromosome for solver configurations

import random
from .base_chromosome import BaseChromosome

# Constants for gene generation
PARENT_SELECT_OP_NUM = 2
XOVER_OP_NUM = 4
MUTATE_OP_NUM = 2
SURVIVE_OP_NUM = 2
TOURNAMENT_SIZE_NUM = 6
XOVER_RATE_NUM = 6
MUTATE_RATE_NUM = 6
OVERALL_LEARN_RATE_NUM = 3
COORDINATE_LEARN_RATE_NUM = 3
POP_SIZE_NUM = 5
OFFSPRING_SIZE_NUM = 5

class SolverChromosome(BaseChromosome):
    """
    Chromosome representing a solver's hyper-parameters.
    """
    def __init__(self, config: dict):
        super().__init__(config)
        # Randomly initialize gene
        self.gene = [
            random.randint(0, PARENT_SELECT_OP_NUM),
            random.randint(1, XOVER_OP_NUM),
            random.randint(1, MUTATE_OP_NUM),
            random.randint(0, SURVIVE_OP_NUM),
            random.randint(1, TOURNAMENT_SIZE_NUM),
            random.randint(1, XOVER_RATE_NUM),
            random.randint(1, MUTATE_RATE_NUM),
            random.randint(1, OVERALL_LEARN_RATE_NUM),
            random.randint(1, COORDINATE_LEARN_RATE_NUM),
            random.randint(1, POP_SIZE_NUM),
            random.randint(1, OFFSPRING_SIZE_NUM)
        ]

    def get_parsed_gene(self):
        """
        Returns a copy of the gene, ensuring that all hyperparameters are correctly
        bounded integers. EA operators might convert them to floats.
        """
        bounds = [
            (0, PARENT_SELECT_OP_NUM),
            (1, XOVER_OP_NUM),
            (1, MUTATE_OP_NUM),
            (0, SURVIVE_OP_NUM),
            (1, TOURNAMENT_SIZE_NUM),
            (1, XOVER_RATE_NUM),
            (1, MUTATE_RATE_NUM),
            (1, OVERALL_LEARN_RATE_NUM),
            (1, COORDINATE_LEARN_RATE_NUM),
            (1, POP_SIZE_NUM),
            (1, OFFSPRING_SIZE_NUM)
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
            (0, SURVIVE_OP_NUM),
            (1, TOURNAMENT_SIZE_NUM),
            (1, XOVER_RATE_NUM),
            (1, MUTATE_RATE_NUM),
            (1, OVERALL_LEARN_RATE_NUM),
            (1, COORDINATE_LEARN_RATE_NUM),
            (1, POP_SIZE_NUM),
            (1, OFFSPRING_SIZE_NUM)
        ]
        for i, (low, high) in enumerate(bounds):
            if random.random() <= rate:
                self.gene[i] = random.randint(low, high)
        return self
