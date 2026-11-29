import random
import math

def uniform_mutate(chrm, mutate_rate, overall_learn, coordinate_learn, VALUE_LB, VALUE_UB, step_size_lb = 1e-10): # 需要知道 upper, lower bound value
    dim = len(chrm.gene)
    for i in range(dim):
        if random.random() <= mutate_rate:
            chrm.gene[i] = random.uniform(VALUE_LB, VALUE_UB)
    return chrm

def nonuniform_mutate(chrm, mutate_rate, overall_learn, coordinate_learn, VALUE_LB, VALUE_UB, step_size_lb = 1e-10):
    dim = len(chrm.gene)
    for i in range(dim):
        if random.random() <= mutate_rate:
            chrm.gene[i] += random.gauss(0, 1)
            if chrm.gene[i] > VALUE_UB: chrm.gene[i] = VALUE_UB
            if chrm.gene[i] < VALUE_LB: chrm.gene[i] = VALUE_LB
    return chrm

def swap_mutate(chrm, mutate_rate, overall_learn, coordinate_learn, VALUE_LB, VALUE_UB, step_size_lb = 1e-10):
    dim = len(chrm.gene)
    if random.random() <= mutate_rate:
        points = sorted(random.sample(range(dim), 2))
        buffer = chrm.gene[points[0]]
        chrm.gene[points[0]] = chrm.gene[points[1]]
        chrm.gene[points[1]] = buffer
    return chrm

def insert_mutate(chrm, mutate_rate, overall_learn, coordinate_learn, VALUE_LB, VALUE_UB, step_size_lb = 1e-10):
    dim = len(chrm.gene)
    if random.random() <= mutate_rate:
        points = sorted(random.sample(range(dim), 2))
        buffer = []
        for i in range(dim):
            if i == (points[0]+1):
                buffer.append(chrm.gene[points[1]])
                if i != points[1]:
                    buffer.append(chrm.gene[i])
            elif i == (points[1]):
                continue
            else:
                buffer.append(chrm.gene[i])
        chrm.gene = buffer
    return chrm

def scramble_mutate(chrm, mutate_rate, overall_learn, coordinate_learn, VALUE_LB, VALUE_UB, step_size_lb = 1e-10):
    dim = len(chrm.gene)
    if random.random() <= mutate_rate:
        points = sorted(random.sample(range(dim), 2))
        subset = chrm.gene[points[0]:points[1]+1]
        random.shuffle(subset)
        chrm.gene[points[0]:points[1]+1] = subset
    return chrm

def inversion_mutate(chrm, mutate_rate, overall_learn, coordinate_learn, VALUE_LB, VALUE_UB, step_size_lb = 1e-10):
    dim = len(chrm.gene)
    if random.random() <= mutate_rate:
        points = sorted(random.sample(range(dim), 2))
        subset = chrm.gene[points[0]:points[1]+1]
        subset = subset[::-1]
        chrm.gene[points[0]:points[1]+1] = subset
    return chrm

def gaussian_perturb_mutate(chrm, mutate_rate, overall_learn, coordinate_learn, VALUE_LB, VALUE_UB, step_size_lb = 1e-10):
    dim = chrm.dim
    overall_noise = random.gauss(0, 1)
    for i in range(dim):
        if random.random() <= mutate_rate:
            # Mutate step size
            chrm.gene[i+dim] = chrm.gene[i+dim] * math.exp(overall_learn*overall_noise + coordinate_learn*random.gauss(0, 1))
            if chrm.gene[i+dim] < step_size_lb: chrm.gene[i+dim] = step_size_lb
            # Mutate x
            chrm.gene[i] = chrm.gene[i] + chrm.gene[i+dim] * random.gauss(0, 1)
            if chrm.gene[i] > VALUE_UB: chrm.gene[i] = VALUE_UB
            if chrm.gene[i] < VALUE_LB: chrm.gene[i] = VALUE_LB
    return chrm