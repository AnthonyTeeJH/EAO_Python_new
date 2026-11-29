# src/generators/base_generator.py
# Abstract base class for GA agents with history tracking

from abc import ABC, abstractmethod

class BaseGenerator(ABC):
    """
    Abstract GA agent class defining the interface for genetic optimization.
    Maintains history records separately from chromosomes.
    """
    def __init__(self, config: dict, evaluator, logger):
        self.config = config
        self.evaluator = evaluator
        self.logger = logger
        self.population = []
        self.best_solution = None
        # history: list of generations, where each generation is a list of individual data
        self.history = []

    def _record_generation(self, gen_idx):
        """Capture the state of the entire population at the end of a generation."""
        gen_data = {
            "generation": gen_idx,
            "individuals": []
        }
        for chrom in self.population:
            gen_data["individuals"].append({
                "id": chrom.id,
                "gene": chrom.gene,
                "fitness": chrom.fitness,
                "metrics": {
                    "raw_fitness": chrom.raw_fitness,
                    "eval_times": chrom.eval_times
                }
            })
        self.history.append(gen_data)

    @abstractmethod
    def initialize_population(self):
        pass

    @abstractmethod
    def evolve(self):
        pass

    def set_solver(self, solver_chrom):
        """Feed the strongest Solver to evaluator"""
        self.evaluator.current_solver = solver_chrom

    def set_problem(self, problem_chrom):
        """Feed the hardest Problem to evaluator"""
        self.evaluator.current_problem = problem_chrom

    def optimize(self):
        prefix = self.__class__.__name__.replace("Generator", "")
        self.history = [] # Reset history for the new round
        
        # Initialize population for a fresh optimization run
        print(f"\r{prefix} Initializing population...", end="", flush=True)
        self.initialize_population()
        
        # Record initial population (Gen 0)
        self._record_generation(0)
        
        for gen in range(self.config['generations']):
            # Refresh generation output
            print(f"\r{prefix} Optimizing... Generation: {gen+1}/{self.config['generations']}                         ", end="", flush=True)
            self.evolve()
            # Record population at end of generation
            self._record_generation(gen + 1)
        
        print() # Newline to prevent overwriting logger

        return self.best_solution
