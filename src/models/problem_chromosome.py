import random
from .base_chromosome import BaseChromosome

SEL_NUM = 5
DIM = 10
LB = -5.0
UB = 5.0
TOTAL_FUNCTIONS = 7
SIGMA_MIN = -2.0
SIGMA_MAX = 2.0


class ProblemChromosome(BaseChromosome):
    """
    Chromosome representing a problem instance to challenge solvers.
    The problem is defined by a composition of several base functions.
    """
    def __init__(self, config: dict):
        super().__init__(config)

        # Initialize gene structure: [indices] + [shifts] + [sigmas]
        # 1. Selection indices: indices of base functions in the composition
        sel = [random.randint(-1, TOTAL_FUNCTIONS - 1) for _ in range(SEL_NUM)]
        if all(x == -1 for x in sel):
            sel[random.randrange(SEL_NUM)] = random.randint(0, TOTAL_FUNCTIONS - 1)
        
        # 2. Shifts: vector for each selected function
        shifts = [random.uniform(LB, UB) for _ in range(SEL_NUM * DIM)]
        
        # 3. Sigmas: stretch factor for each selected function
        sigmas = [random.uniform(SIGMA_MIN, SIGMA_MAX) for _ in range(SEL_NUM)]
        
        self.gene = sel + shifts + sigmas

    def get_problem_dimensions(self):
        return SEL_NUM, DIM, LB, UB


    def get_parsed_gene(self):
        """
        Returns a copy of the gene, explicitly ensuring that the selection 
        function indices are correctly bounded integers.
        """
        safe_gene = list(self.gene)
        for i in range(SEL_NUM):
            safe_gene[i] = max(-1, min(TOTAL_FUNCTIONS - 1, int(round(safe_gene[i]))))
        return safe_gene

    def crossover(self, other, config):
        """
        Perform crossover between two problem chromosomes.
        """
        rate = config.get('crossover_rate', 0.9)
        alpha = config.get('xover_alpha', 0.8)
        
        child1 = self.__class__(self.config)
        child2 = self.__class__(self.config)
        
        clen = len(self.gene)

        # 1. Crossover on the combinatorial of selected function
        if random.random() < rate:
            for i in range(SEL_NUM):
                if random.random() <= 0.5:
                    child1.gene[i] = other.gene[i]
                    child2.gene[i] = self.gene[i]
                else:
                    child1.gene[i] = self.gene[i]
                    child2.gene[i] = other.gene[i]
        else:
            child1.gene[:SEL_NUM] = self.gene[:SEL_NUM]
            child2.gene[:SEL_NUM] = other.gene[:SEL_NUM]
        
        # Ensure at least one function is active
        for child in [child1, child2]:
            if all(x == -1 for x in child.gene[:SEL_NUM]):
                child.gene[random.randrange(SEL_NUM)] = random.randint(0, TOTAL_FUNCTIONS - 1)

        # 2. Crossover on the function shift (Arithmetic crossover)
        if random.random() < rate:
            # Shift part starts after sel_num and ends before sigmas (last sel_num elements)
            for i in range(SEL_NUM, clen - SEL_NUM):
                if random.random() <= 0.5:
                    child1.gene[i] = self.gene[i] * alpha + other.gene[i] * (1 - alpha)
                    child2.gene[i] = other.gene[i] * alpha + self.gene[i] * (1 - alpha)
                else:
                    child1.gene[i] = self.gene[i]
                    child2.gene[i] = other.gene[i]
        else:
            child1.gene[SEL_NUM:clen - SEL_NUM] = self.gene[SEL_NUM:clen - SEL_NUM]
            child2.gene[SEL_NUM:clen - SEL_NUM] = other.gene[SEL_NUM:clen - SEL_NUM]

        # 3. Crossover on the function stretch (sigmas)
        if random.random() < rate:
            for i in range(clen - SEL_NUM, clen):
                if random.random() <= 0.5:
                    child1.gene[i] = self.gene[i] * alpha + other.gene[i] * (1 - alpha)
                    child2.gene[i] = other.gene[i] * alpha + self.gene[i] * (1 - alpha)
                else:
                    child1.gene[i] = self.gene[i]
                    child2.gene[i] = other.gene[i]
        else:
            child1.gene[clen - SEL_NUM:] = self.gene[clen - SEL_NUM:]
            child2.gene[clen - SEL_NUM:] = other.gene[clen - SEL_NUM:]
                    
        return child1, child2

    def mutate(self, config):
        """
        Perform mutation on the problem chromosome.
        """
        rate = config.get('mutation_rate', 0.1)
        clen = len(self.gene)
        
        mut_part = random.randint(1, 3)
        if mut_part == 1:
            # Mutate function selection
            for i in range(SEL_NUM):
                if random.random() < rate:
                    self.gene[i] = random.randint(-1, TOTAL_FUNCTIONS - 1)
            # Ensure at least one function is active
            if all(x == -1 for x in self.gene[:SEL_NUM]):
                self.gene[random.randrange(SEL_NUM)] = random.randint(0, TOTAL_FUNCTIONS - 1)
        
        elif mut_part == 2:
            # Mutate function shifts per block
            for func_idx in range(SEL_NUM):
                if random.random() < rate:
                    start_idx = SEL_NUM + func_idx * DIM
                    end_idx = SEL_NUM + (func_idx + 1) * DIM
                    for i in range(start_idx, end_idx):
                        self.gene[i] = random.uniform(LB, UB)
        
        elif mut_part == 3:
            # Mutate function stretch (sigmas)
            for i in range(clen - SEL_NUM, clen):
                if random.random() < rate:
                    self.gene[i] = random.uniform(SIGMA_MIN, SIGMA_MAX)
                    
        return self
