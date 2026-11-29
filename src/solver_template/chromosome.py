import random

class ESChromosome:
    """
    Inner-loop chromosome for Evolutionary Strategy.
    Holds coordinate genes and step-size genes (sigma).
    """
    def __init__(self, dim, lb, ub):
        self.dim = dim
        self.lb = lb
        self.ub = ub
        self.fitness = float('inf')
        self.gap = 0.0
        
        # Initialize coordinates uniformly within bounds
        coordinate_genes = [random.uniform(lb, ub) for _ in range(dim)]
        # Initialize step sizes to 1.0
        step_sizes = [1.0] * dim
        self.gene = coordinate_genes + step_sizes
