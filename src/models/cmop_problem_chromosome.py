# src/models/cmop_problem_chromosome.py
# Chromosome for constrained multi-objective problem generator settings.

import random
from .base_chromosome import BaseChromosome

CMOP_M = 2
CMOP_N = 10
CMOP_LB = 0.0
CMOP_UB = 1.0
REFERENCE_POINTS = 1000
K_MAX = 1
P_MAX = 3
Q_MAX = 5
A_MIN = 1.0
A_MAX = 30.0
B_MIN = 0.0
B_MAX = 1.0
D_MIN = 0.0
D_MAX = 0.8
E_MIN = 0.1
E_MAX = 1.5
R_MIN = 0.01
R_MAX = 0.5


def random_distance_interval():
    d = random.uniform(D_MIN, D_MAX)
    e = random.uniform(max(E_MIN, d + 1e-3), E_MAX)
    return e, d


class CMOPProblemChromosome(BaseChromosome):
    """
    Chromosome representing a CMOP instance:
    (K, P, Q, a, b, e, d, r)
    """
    problem_template = "cmop"

    def __init__(self, config: dict):
        super().__init__(config)
        self.m = CMOP_M
        self.n = CMOP_N
        self.lb = CMOP_LB
        self.ub = CMOP_UB
        self.reference_points = REFERENCE_POINTS

        e, d = random_distance_interval()
        self.gene = [
            random.randint(0, K_MAX),
            random.randint(0, P_MAX),
            random.randint(0, Q_MAX),
            random.uniform(A_MIN, A_MAX),
            random.uniform(B_MIN, B_MAX),
            e,
            d,
            random.uniform(R_MIN, R_MAX),
        ]

        self.gene = self.get_parsed_gene()

    def get_parsed_gene(self):
        parsed = list(self.gene)
        parsed[0] = max(0, min(K_MAX, int(round(parsed[0]))))
        parsed[1] = max(0, min(P_MAX, int(round(parsed[1]))))
        parsed[2] = max(0, min(Q_MAX, int(round(parsed[2]))))
        parsed[3] = max(A_MIN, min(A_MAX, float(parsed[3])))
        parsed[4] = max(B_MIN, min(B_MAX, float(parsed[4])))
        parsed[6] = max(D_MIN, min(D_MAX, float(parsed[6])))
        min_e = max(E_MIN, parsed[6] + 1e-3)
        parsed[5] = max(min_e, min(E_MAX, float(parsed[5])))
        parsed[7] = max(R_MIN, min(R_MAX, float(parsed[7])))
        return parsed

    def get_phi_dict(self):
        parsed = self.get_parsed_gene()
        return {
            'K': int(parsed[0]),
            'P': int(parsed[1]),
            'Q': int(parsed[2]),
            'a': float(parsed[3]),
            'b': float(parsed[4]),
            'e': float(parsed[5]),
            'd': float(parsed[6]),
            'r': float(parsed[7]),
        }

    def crossover(self, other, config):
        rate = config.get('crossover_rate', 0.9)
        alpha = config.get('xover_alpha', 0.8)
        child1 = self.__class__(self.config)
        child2 = self.__class__(self.config)

        if random.random() < rate:
            for i in range(3):
                if random.random() <= 0.5:
                    child1.gene[i] = self.gene[i]
                    child2.gene[i] = other.gene[i]
                else:
                    child1.gene[i] = other.gene[i]
                    child2.gene[i] = self.gene[i]

            for i in range(3, len(self.gene)):
                if random.random() <= 0.5:
                    child1.gene[i] = self.gene[i] * alpha + other.gene[i] * (1 - alpha)
                    child2.gene[i] = other.gene[i] * alpha + self.gene[i] * (1 - alpha)
                else:
                    child1.gene[i] = other.gene[i] * alpha + self.gene[i] * (1 - alpha)
                    child2.gene[i] = self.gene[i] * alpha + other.gene[i] * (1 - alpha)
        else:
            child1.gene = self.gene[:]
            child2.gene = other.gene[:]

        child1.gene = child1.get_parsed_gene()
        child2.gene = child2.get_parsed_gene()
        return child1, child2

    def mutate(self, config):
        rate = config.get('mutation_rate', 0.1)

        integer_bounds = [
            (0, K_MAX),
            (0, P_MAX),
            (0, Q_MAX),
        ]
        for i, (low, high) in enumerate(integer_bounds):
            if random.random() < rate:
                self.gene[i] = random.randint(low, high)

        float_bounds = [
            (3, A_MIN, A_MAX),
            (4, B_MIN, B_MAX),
            (5, E_MIN, E_MAX),
            (6, D_MIN, D_MAX),
            (7, R_MIN, R_MAX),
        ]
        for i, low, high in float_bounds:
            if random.random() < rate:
                self.gene[i] = random.uniform(low, high)

        self.gene = self.get_parsed_gene()
        return self
