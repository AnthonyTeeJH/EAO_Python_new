# src/operators/selection.py
# Parent and survivor selection operators for GA

import random

def select_parents(population, config, maximize=False):
    """
    Select parent pairs for mating using tournament selection.
    :param population: list of chromosomes
    :param config: GA configuration dict
    :param maximize: bool, if True, favor higher fitness
    :return: list of tuples (parent1, parent2)
    """
    k = config.get('k_tournament', len(population))
    parents = []
    num_pairs = len(population) // 2
    for _ in range(num_pairs):
        # tournament for first parent
        candidates = random.sample(population, k)
        if maximize:
            p1 = max(candidates, key=lambda c: c.fitness)
        else:
            p1 = min(candidates, key=lambda c: c.fitness)
            
        # tournament for second parent
        candidates = random.sample(population, k)
        if maximize:
            p2 = max(candidates, key=lambda c: c.fitness)
        else:
            p2 = min(candidates, key=lambda c: c.fitness)
            
        parents.append((p1, p2))
    return parents

def select_survivors(candidates, config, maximize=False):
    """
    Select the next generation population using elitism.
    :param candidates: list of chromosomes (parents + offspring)
    :param config: GA configuration dict
    :param maximize: bool, if True, favor higher fitness
    :return: list of survivors
    """
    pop_size = config['pop_size']
    sorted_candidates = sorted(candidates, key=lambda c: c.fitness, reverse=maximize)
    return sorted_candidates[:pop_size]
