import random
from src.solver_template.fps_utils import fitness_proportionate_weights

def random_parent_selection(pool, k=4):
    return pool[random.randint(0, (len(pool)-1))]

def tournament_parent_selection(pool, k):
    if k > len(pool):
        k = len(pool)
    candidates = random.sample(pool, k)
    return min(candidates, key=lambda chrm: chrm.fitness)

def fps_parent_selection(pool, k=4):
    weights = fitness_proportionate_weights(pool)
    return random.choices(pool, weights)[0]
