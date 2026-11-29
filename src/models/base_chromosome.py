# src/models/base_chromosome.py
# Abstract base class for chromosomes with minimal attributes

import uuid

class BaseChromosome:
    """
    Abstract chromosome class with gene and unique identifier.
    """
    def __init__(self, config: dict):
        self.config = config
        self.id = str(uuid.uuid4())  # unique ID for history tracking
        self.gene = []
        self.fitness = None
        self.raw_fitness = []
        self.eval_times = []

    def __repr__(self):
        return f"<{self.__class__.__name__} id={self.id} fitness={self.fitness}>"
