# src/utils/EA_self_adaptive_framework.py
# Evolutionary Algorithm framework for single-objective problems

import random
import time
import math
import pickle
import os
import copy
from src.problem_template.comp_problem import Com_Problem
from src.solver_template.chromosome import ESChromosome
from src.utils.debugger import debugger

# Adjusting import paths for the operators
from src.solver_template.parent_select_operators import random_parent_selection, tournament_parent_selection, fps_parent_selection
from src.solver_template.xover_operators import whole_arithmetic_xover, single_arithmetic_xover, simple_xover, uniform_xover, n_points_xover, two_points_xover, one_point_xover
from src.solver_template.mutate_operators import gaussian_perturb_mutate, uniform_mutate, nonuniform_mutate
from src.solver_template.survival_select_operators import random_survival_selection, tournament_survival_selection, fps_survival_selection, elitism_survival_selection, generational_survival_selection

#### GA Parameters ####
EVAL_TERMINATION   = 30000

def evaluate(gene:list, problem: Com_Problem, dim: int) -> float:
    # `obj_value` is the fitness we want to minimize
    obj_value = float(problem.test(gene[:dim]))
    if not math.isfinite(obj_value):
        raise ValueError("Problem returned a non-finite objective value")
    return obj_value

class Solver:
    """
    Wraps GA components to optimize a Com_Problem instance.
    """
    def __init__(self, algo_components, dim, lb, ub, max_evaluations=None):
        if max_evaluations is not None and (
                isinstance(max_evaluations, bool)
                or not isinstance(max_evaluations, int) or max_evaluations <= 0):
            raise ValueError("max_evaluations must be a positive integer")
        self.max_evaluations = EVAL_TERMINATION if max_evaluations is None else max_evaluations
        parent_select_op ={
            0: random_parent_selection,
            1: tournament_parent_selection,
            2: fps_parent_selection
        }
        xover_op = {
            1: whole_arithmetic_xover,
            2: single_arithmetic_xover,
            3: simple_xover,
            4: uniform_xover
        }
        mutate_op = {
            1: uniform_mutate,
            2: gaussian_perturb_mutate
        }
        survival_select_op ={
            0: random_survival_selection,
            1: elitism_survival_selection,
            2: generational_survival_selection
        }
        tournament_size ={
            1:2,
            2:4,
            3:8,
            4:16,
            5:32,
            6:64
        } 
        crossover_rate = {
            1: 0.0,
            2: 0.2,
            3: 0.4,
            4: 0.6,
            5: 0.8,
            6: 1.0
        }
        mutation_rate = { 
            1: 0.0,
            2: 2.0,
            3: 4.0,
            4: 6.0,
            5: 8.0,
            6: 10.0
        }
        overall_learning_rate = {
            1: 0.1,
            2: 1.0,
            3: 10.0
        }
        coordinate_wise_learning_rate = {
            1: 0.1,
            2: 1.0,
            3: 10.0
        }
        population_size = { 
            1: 40,
            2: 80,
            3: 160,
            4: 320,
            5: 640
        }
        offspring_size = { 
            1: 0.5,
            2: 1.0,
            3: 2.0,
            4: 4.0,
            5: 8.0
        }
        
        #### Variable declaration ####
        
        # Operators
        self.parent_select_op = parent_select_op.get(algo_components[0])
        self.xover_op = xover_op.get(algo_components[1])
        self.mutate_op = mutate_op.get(algo_components[2])
        self.survival_select_op = survival_select_op.get(algo_components[3])
        # Parameters
        self.tournament_size = tournament_size.get(algo_components[4])
        self.xover_rate = crossover_rate.get(algo_components[5])
        
        self.mutate_rate = mutation_rate.get(algo_components[6])/dim
        
        self.ovr_learn_rate = overall_learning_rate.get(algo_components[7])/math.sqrt(2*dim)
        self.coor_learn_rate = coordinate_wise_learning_rate.get(algo_components[8])/math.sqrt(2*math.sqrt(dim))
        self.pop_size = population_size.get(algo_components[9])
        self.offspring_size = offspring_size.get(algo_components[10])
        
        self.xover_alpha = 0.8
        self.mutate_sigma = 1.0
    
        self.dim = dim
        self.lb = lb
        self.ub = ub
        self.pop = []
        self.best_so_far = None
        self.evaluation = 0
        self.gen = 0
        self.historical_data_eval_num = []
        self.start_time = time.time()

        self.highest_obj_value = float('-inf')

        #### Initialize variables #### 
        self.pop = [ESChromosome(dim=self.dim, lb=self.lb, ub=self.ub) for _ in range(self.pop_size)]
        self.best_so_far = None
        self.best_fitness_history = []
        
        self.time_breakdown = {
            'parent_selection': 0.0,
            'xover_mutate': 0.0,
            'evaluation': 0.0,
            'survival_selection': 0.0
        }

    def evolve(self, problem: Com_Problem):
        self.gen += 1
        offspring = []

        #### Reproduction ####
        target_offspring_count = int(self.offspring_size * self.pop_size)
        while len(offspring) < target_offspring_count:

            #### Parent selection ####
            t0 = time.time()
            op_params = [self.pop, self.tournament_size]
            if self.parent_select_op is None:
                p1 = random.choice(self.pop)
                p2 = random.choice(self.pop)
            else:
                p1 = self.parent_select_op(*op_params)
                p2 = self.parent_select_op(*op_params)
            self.time_breakdown['parent_selection'] += time.time() - t0

            #### Crossover ####
            t0 = time.time()
            if self.xover_op is not None and self.xover_op != 0:
                op_params = [p1, p2, self.xover_rate, self.dim, self.xover_alpha]
                c1, c2 = self.xover_op(*op_params)
                #### Mutation ####
                if self.mutate_op is not None and self.mutate_op != 0:
                    op_params = [c1, self.mutate_rate, self.ovr_learn_rate, self.coor_learn_rate, self.lb, self.ub]
                    c1 = self.mutate_op(*op_params)
                    op_params = [c2, self.mutate_rate, self.ovr_learn_rate, self.coor_learn_rate, self.lb, self.ub]
                    c2 = self.mutate_op(*op_params)
            else:
                #### Mutation ####
                if self.mutate_op is not None and self.mutate_op != 0:
                    c1 = copy.deepcopy(p1)
                    c2 = copy.deepcopy(p2)
                    op_params = [c1, self.mutate_rate, self.ovr_learn_rate, self.coor_learn_rate, self.lb, self.ub]
                    c1 = self.mutate_op(*op_params)
                    op_params = [c2, self.mutate_rate, self.ovr_learn_rate, self.coor_learn_rate, self.lb, self.ub]
                    c2 = self.mutate_op(*op_params)
                else: 
                    # With both operators disabled, offspring inherit the parents.
                    c1 = copy.deepcopy(p1)
                    c2 = copy.deepcopy(p2)
            self.time_breakdown['xover_mutate'] += time.time() - t0
            
            offspring += [c1, c2]
        
        # Trim explicitly if generated odd total count relative to target
        offspring = offspring[:target_offspring_count]
        
        #### Evaluate offspring ####
        t0 = time.time()
        for i, chrm in enumerate(offspring):
            chrm.fitness = evaluate(chrm.gene, problem, self.dim)
            chrm.gap = chrm.fitness / 100
            self.evaluation += 1

            if chrm.fitness < self.best_so_far.fitness:
                self.best_so_far = chrm
            if chrm.fitness > self.highest_obj_value:
                self.highest_obj_value = chrm.fitness
        self.time_breakdown['evaluation'] += time.time() - t0

        info = {'Problem': problem, 'Eval': self.evaluation, 'BestFitness': self.best_so_far.fitness, 'BestGap': self.best_so_far.gap, 'Mode': 'Gen', 'Generation': self.gen, 'Time': time.time()-self.start_time}
        self.historical_data_eval_num.append(info)
        self.best_fitness_history.append(self.best_so_far.fitness)

        #### Survival selection ####
        t0 = time.time()
        op_params = [self.pop, offspring]
        if self.survival_select_op is not None and self.survival_select_op != 0:
            self.pop = self.survival_select_op(*op_params)
        else:
            self.pop = (self.pop + offspring)[:self.pop_size]
        self.time_breakdown['survival_selection'] += time.time() - t0

    def optimize(self, problem: Com_Problem, run=1, total_runs=1, result_dir=None, record_data=False, round=0, display=False) -> tuple:
        #### Initial Evaluate ####
        if self.evaluation == 0:
            self.best_so_far = self.pop[0]
            for i, chrm in enumerate(self.pop):
                chrm.fitness = evaluate(chrm.gene, problem, self.dim)
                chrm.gap = chrm.fitness/100
                self.evaluation += 1

                if chrm.fitness < self.best_so_far.fitness:
                    self.best_so_far = chrm
                if chrm.fitness > self.highest_obj_value:
                    self.highest_obj_value = chrm.fitness

            info = {'Problem': problem, 'Eval': self.evaluation, 'BestFitness': self.best_so_far.fitness, 'BestGap': self.best_so_far.gap, 'Mode': 'Gen', 'Generation': self.gen, 'Time': time.time()-self.start_time}
            self.historical_data_eval_num.append(info)
            self.best_fitness_history.append(self.best_so_far.fitness)

        if display:
            debugger.print_progress("")
            debugger.print_progress(f"Generation {0: 4d}, Eval num {self.evaluation: 4d}, best fitness = {self.best_so_far.fitness:4.4f}")
        
        ### Evolve the population ###
        while self.evaluation < self.max_evaluations:
            self.evolve(problem)
            if display:
                debugger.print_progress(f"\rGeneration {self.gen: 4d}, Eval num {self.evaluation: 4d}/{self.max_evaluations}, best fitness = {self.best_so_far.fitness:4.4f}", end="", flush=True)
            else:
                # Lightweight progress indicator for terminal
                pid = os.getpid() # Use os.getpid instead of importing multiprocessing
                debugger.print_progress(f"\r[Worker-{pid} Repeat {run}/{total_runs} Engine Running...] Eval: {self.evaluation}/{self.max_evaluations}", end="", flush=True)
                
        if not display:
            # Clear progress text to keep logs clean
            debugger.clear_progress()
            
        if record_data and result_dir:
            os.makedirs(result_dir, exist_ok=True)
            with open(os.path.join(result_dir, f'round_{round}_run_{run}.pickle'), 'wb') as f:
                pickle.dump(self.historical_data_eval_num, f)
                
        # Returns 3 variables (expected by evaluator unpacking logic)
        return self.best_so_far.fitness, self.evaluation, self.highest_obj_value
