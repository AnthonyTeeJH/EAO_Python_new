import random
from src.solver_template.chromosome import ESChromosome as Chromosome

def whole_arithmetic_xover(parent1, parent2, xover_rate, dimension, alpha):
    lower_bound = parent1.lb
    upper_bound = parent1.ub
    child1, child2 = Chromosome(dimension,lower_bound,upper_bound), Chromosome(dimension,lower_bound,upper_bound)

    if random.random() < xover_rate:
        for i in range(len(parent1.gene)):
            child1.gene[i] = alpha*parent1.gene[i] + (1-alpha)*parent2.gene[i]
            child2.gene[i] = alpha*parent2.gene[i] + (1-alpha)*parent1.gene[i]
    else:
        child1.gene = parent1.gene[:]
        child2.gene = parent2.gene[:]
    
    return child1, child2

def single_arithmetic_xover(parent1, parent2, xover_rate, dimension, alpha):
    lower_bound = parent1.lb
    upper_bound = parent1.ub
    child1, child2 = Chromosome(dimension,lower_bound,upper_bound), Chromosome(dimension,lower_bound,upper_bound)
    k = random.randint(0,len(parent1.gene)-1)

    if random.random() < xover_rate:
        child1.gene = parent1.gene[:k] + [alpha*parent2.gene[k] + (1-alpha)*parent1.gene[k]] + parent1.gene[k+1:]
        child2.gene = parent2.gene[:k] + [alpha*parent1.gene[k] + (1-alpha)*parent2.gene[k]] + parent2.gene[k+1:]
    else:
        child1.gene = parent1.gene[:]
        child2.gene = parent2.gene[:]
    
    return child1, child2

def simple_xover(parent1, parent2, xover_rate, dimension, alpha):
    lower_bound = parent1.lb
    upper_bound = parent1.ub
    child1, child2 = Chromosome(dimension,lower_bound,upper_bound), Chromosome(dimension,lower_bound,upper_bound)
    k = random.randint(0,len(parent1.gene)-1)

    if random.random() < xover_rate:
        child1.gene[:k] = parent1.gene[:k]
        child2.gene[:k] = parent2.gene[:k]
        for i in range(k,len(parent1.gene)):
            child1.gene[i] = alpha*parent2.gene[i] + (1-alpha)*parent1.gene[i]
            child2.gene[i] = alpha*parent1.gene[i] + (1-alpha)*parent2.gene[i]
    else:
        child1.gene = parent1.gene[:]
        child2.gene = parent2.gene[:]
    
    return child1, child2

def uniform_xover(parent1, parent2, xover_rate, dimension, alpha = 0.6):
    lower_bound = parent1.lb
    upper_bound = parent1.ub
    child1, child2 = Chromosome(dimension,lower_bound,upper_bound), Chromosome(dimension,lower_bound,upper_bound)
    
    if random.random() < xover_rate:
        for i in range(len(parent1.gene)):
            if random.random() <= 0.5:
                child1.gene[i] = parent1.gene[i]
                child2.gene[i] = parent2.gene[i]
            else:
                child1.gene[i] = parent2.gene[i]
                child2.gene[i] = parent1.gene[i]
    else:
        child1.gene = parent1.gene[:]
        child2.gene = parent2.gene[:]
    
    return child1, child2

def n_points_xover(parent1, parent2, xover_rate, dimension, alpha = 0.6):
    lower_bound = parent1.lb
    upper_bound = parent1.ub
    child1, child2 = Chromosome(dimension,lower_bound,upper_bound), Chromosome(dimension,lower_bound,upper_bound)

    parent1_a = parent1.gene[:dimension]
    parent1_b = parent1.gene[dimension:]
    parent2_a = parent2.gene[:dimension]
    parent2_b = parent2.gene[dimension:]

    if random.random() < xover_rate and dimension > 1:
        n = random.randint(1,dimension-1)
        points = sorted(random.sample(range(1, len(parent1_a)), n))
        last_point = 0
        current_parent = parent1
        for point in points:
            child1.gene[last_point:point] = current_parent.gene[last_point:point]
            if current_parent == parent1:
                child2.gene[last_point:point] = parent2.gene[last_point:point]
            else:
                child2.gene[last_point:point] = parent1.gene[last_point:point]
            last_point = point
            current_parent = parent2 if current_parent is parent1 else parent1
        child1.gene[last_point:dimension] = current_parent.gene[last_point:dimension]
        child2.gene[last_point:dimension] = parent2.gene[last_point:dimension] if current_parent is parent1 else parent1.gene[last_point:dimension]

        n = random.randint(1,dimension-1)
        points = sorted(random.sample(range(dimension+1, len(parent1.gene)), n))
        last_point = dimension
        current_parent = parent1
        for point in points:
            child1.gene[last_point:point] = current_parent.gene[last_point:point]
            if current_parent == parent1:
                child2.gene[last_point:point] = parent2.gene[last_point:point]
            else:
                child2.gene[last_point:point] = parent1.gene[last_point:point]
            last_point = point
            current_parent = parent2 if current_parent is parent1 else parent1
        child1.gene[last_point:] = current_parent.gene[last_point:]
        child2.gene[last_point:] = parent2.gene[last_point:] if current_parent is parent1 else parent1.gene[last_point:]
    else:
        child1.gene = parent1.gene[:]
        child2.gene = parent2.gene[:]
    
    return child1, child2

def two_points_xover(parent1, parent2, xover_rate, dimension, alpha = 0.6):
    lower_bound = parent1.lb
    upper_bound = parent1.ub
    child1, child2 = Chromosome(dimension,lower_bound,upper_bound), Chromosome(dimension,lower_bound,upper_bound)

    parent1_a = parent1.gene[:dimension]
    if random.random() < xover_rate and dimension > 1:
        n_points = min(2, dimension - 1)
        points = sorted(random.sample(range(1, len(parent1_a)), n_points))
        last_point = 0
        current_parent = parent1
        for point in points:
            child1.gene[last_point:point] = current_parent.gene[last_point:point]
            if current_parent == parent1:
                child2.gene[last_point:point] = parent2.gene[last_point:point]
            else:
                child2.gene[last_point:point] = parent1.gene[last_point:point]
            last_point = point
            current_parent = parent2 if current_parent is parent1 else parent1
        child1.gene[last_point:dimension] = current_parent.gene[last_point:dimension]
        child2.gene[last_point:dimension] = parent2.gene[last_point:dimension] if current_parent is parent1 else parent1.gene[last_point:dimension]

        points = sorted(random.sample(range(dimension + 1, len(parent1.gene)), n_points))
        last_point = dimension
        current_parent = parent1
        for point in points:
            child1.gene[last_point:point] = current_parent.gene[last_point:point]
            if current_parent == parent1:
                child2.gene[last_point:point] = parent2.gene[last_point:point]
            else:
                child2.gene[last_point:point] = parent1.gene[last_point:point]
            last_point = point
            current_parent = parent2 if current_parent is parent1 else parent1
        child1.gene[last_point:] = current_parent.gene[last_point:]
        child2.gene[last_point:] = parent2.gene[last_point:] if current_parent is parent1 else parent1.gene[last_point:]
    else:
        child1.gene = parent1.gene[:]
        child2.gene = parent2.gene[:]
    return child1, child2

def one_point_xover(parent1, parent2, xover_rate, dimension, alpha = 0.6):
    lower_bound = parent1.lb
    upper_bound = parent1.ub
    child1, child2 = Chromosome(dimension,lower_bound,upper_bound), Chromosome(dimension,lower_bound,upper_bound)

    if random.random() < xover_rate and dimension > 1:
        point = random.randint(1,dimension-1)
        child1.gene = parent1.gene[:point] + parent2.gene[point:]
        child2.gene = parent2.gene[:point] + parent1.gene[point:]

        point = random.randint(dimension,2*dimension-1)
        child1.gene[dimension:] = parent1.gene[dimension:point] + parent2.gene[point:]
        child2.gene[dimension:] = parent2.gene[dimension:point] + parent1.gene[point:]
    else:
        child1.gene = parent1.gene[:]
        child2.gene = parent2.gene[:]
    return child1, child2

# Crossover operation 不同 part 獨立 crossover
