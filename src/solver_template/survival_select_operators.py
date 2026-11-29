import random
from src.solver_template.fps_utils import fitness_proportionate_weights

def random_survival_selection(parent_pool, offspring_pool):
    n_survivor = len(parent_pool)
    pool = parent_pool + offspring_pool
    random.shuffle(pool)
    return pool[:n_survivor]

def tournament_survival_selection(parent_pool, offspring_pool, k=4):
    n_survivor = len(parent_pool)
    pool = parent_pool + offspring_pool
    if k > len(pool):
        k = len(pool)
    
    survivor_pool = []
    for _ in range(n_survivor):
        candidates = random.sample(pool, k)
        survivor_pool.append(min(candidates, key=lambda chrm: chrm.fitness))
    return survivor_pool

def fps_survival_selection(parent_pool, offspring_pool):
    n_survivor = len(parent_pool)
    pool = parent_pool + offspring_pool
    weights = fitness_proportionate_weights(pool)
    return random.choices(pool, weights, k=n_survivor)

def elitism_survival_selection(parent_pool, offspring_pool):
    n_survivor = len(parent_pool)
    pool = parent_pool + offspring_pool
    sorted_pool = sorted(pool, key=lambda chrm:chrm.fitness, reverse=False)
    return sorted_pool[:n_survivor]

def generational_survival_selection(parent_pool, offspring_pool):
    n_survivor = len(parent_pool)
    sorted_pool = sorted(offspring_pool, key=lambda chrm:chrm.fitness, reverse=False)
    return sorted_pool[:n_survivor]

# parent_pool = [Chromosome(dim=5, lb=-5, ub=5) for i in range(10)]
# offspring_pool = [Chromosome(dim=5, lb=-5, ub=5) for i in range(10)]

# for i, chrm in enumerate(parent_pool):
#     print(f"Evaluating {(i/10)*100: 3.1f}%", end="\r")
#     chrm.fitness = 10+i

# for i, chrm in enumerate(offspring_pool):
#     print(f"Evaluating {(i/10)*100: 3.1f}%", end="\r")
#     chrm.fitness = 20+i

# pool = fps_survival_selection(parent_pool, offspring_pool)
