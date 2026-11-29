# src/solver_template/MOEAD_framework.py
# MOEA/D framework for constrained multi-objective problems.

import math
import random
import time
import numpy as np

EVAL_TERMINATION = 30000


class MOEADIndividual:
    def __init__(self, dim, lb, ub):
        self.gene = np.random.uniform(lb, ub, dim)
        self.objectives = None
        self.cv = float('inf')


def dominates(a_obj, a_cv, b_obj, b_cv):
    if a_cv <= 0.0 and b_cv > 0.0:
        return True
    if a_cv > 0.0 and b_cv <= 0.0:
        return False
    if a_cv > 0.0 and b_cv > 0.0:
        return a_cv < b_cv
    return np.all(a_obj <= b_obj) and np.any(a_obj < b_obj)


def nondominated_filter(individuals):
    front = []
    for cand in individuals:
        is_dominated = False
        for other in individuals:
            if other is cand:
                continue
            if dominates(other.objectives, other.cv, cand.objectives, cand.cv):
                is_dominated = True
                break
        if not is_dominated:
            front.append(cand)
    return front


def calculate_igd(front_points, reference_points):
    if reference_points is None or len(reference_points) == 0:
        return float('inf')
    if front_points is None or len(front_points) == 0:
        return float('inf')

    front = np.asarray(front_points, dtype=np.float64)
    ref = np.asarray(reference_points, dtype=np.float64)
    distances = []
    for point in ref:
        distances.append(np.min(np.linalg.norm(front - point, axis=1)))
    return float(np.mean(distances))


class MOEADSolver:
    """
    MOEA/D with fixed Tchebycheff decomposition.

    Components:
    (o_s, o_c, o_m, o_r, mu, lambda, p_c, p_m, k, alpha, sigma, eta)
    eta:
      0: constraint dominance principle
      1: stochastic ranking
      2: epsilon constrained
    """
    def __init__(self, algo_components, dim, lb, ub, n_objectives=2):
        pop_size = {
            1: 40,
            2: 80,
            3: 160,
            4: 320,
            5: 640,
        }
        offspring_size = {
            1: 1,
            2: 2,
            3: 4,
        }
        crossover_rate = {
            1: 0.0,
            2: 0.2,
            3: 0.4,
            4: 0.6,
            5: 0.8,
            6: 1.0,
        }
        mutation_rate = {
            1: 0.0,
            2: 1.0,
            3: 2.0,
            4: 4.0,
            5: 8.0,
            6: 10.0,
        }
        tournament_size = {
            1: 2,
            2: 4,
            3: 8,
            4: 16,
            5: 32,
            6: 64,
        }
        xover_alpha = {
            1: 0.2,
            2: 0.4,
            3: 0.6,
            4: 0.8,
            5: 1.0,
        }
        mutate_sigma = {
            1: 0.01,
            2: 0.03,
            3: 0.05,
            4: 0.1,
            5: 0.2,
        }

        self.parent_select_op = algo_components[0]
        self.xover_op = algo_components[1]
        self.mutate_op = algo_components[2]
        self.replacement_op = algo_components[3]
        self.pop_size = pop_size.get(algo_components[4], 80)
        self.offspring_size = offspring_size.get(algo_components[5], 1)
        self.xover_rate = crossover_rate.get(algo_components[6], 0.8)
        self.mutate_rate = mutation_rate.get(algo_components[7], 2.0) / dim
        self.tournament_size = tournament_size.get(algo_components[8], 4)
        self.xover_alpha = xover_alpha.get(algo_components[9], 0.8)
        self.mutate_sigma = mutate_sigma.get(algo_components[10], 0.05)
        self.constraint_handling = algo_components[11]

        self.dim = dim
        self.lb = lb
        self.ub = ub
        self.n_objectives = n_objectives
        self.evaluation = 0
        self.gen = 0
        self.start_time = time.time()
        self.weights = self._init_weights()
        self.neighbors = self._init_neighbors()
        self.pop = [MOEADIndividual(dim, lb, ub) for _ in range(self.pop_size)]
        self.ideal_point = np.full(self.n_objectives, float('inf'))
        self.archive = []

    def _init_weights(self):
        if self.n_objectives == 2:
            if self.pop_size == 1:
                return np.array([[0.5, 0.5]], dtype=np.float64)
            vals = np.linspace(0.0, 1.0, self.pop_size)
            return np.column_stack((vals, 1.0 - vals))

        raw = np.random.dirichlet(np.ones(self.n_objectives), self.pop_size)
        return raw.astype(np.float64)

    def _init_neighbors(self):
        distances = np.linalg.norm(self.weights[:, None, :] - self.weights[None, :, :], axis=2)
        t_size = min(max(2, self.tournament_size), self.pop_size)
        return np.argsort(distances, axis=1)[:, :t_size]

    def _evaluate_individual(self, individual, problem):
        objectives, cv = problem.test(individual.gene)
        objectives = np.asarray(objectives, dtype=np.float64)
        cv = float(cv)
        if not np.all(np.isfinite(objectives)) or not math.isfinite(cv):
            raise ValueError("Problem returned non-finite objectives or constraint violation")
        individual.objectives = objectives
        individual.cv = cv
        self.ideal_point = np.minimum(self.ideal_point, individual.objectives)
        self.evaluation += 1

    def _scalar_fitness(self, individual, weight):
        safe_weight = np.maximum(weight, 1e-12)
        return float(np.max(safe_weight * np.abs(individual.objectives - self.ideal_point)))

    def _compare(self, candidate, incumbent, weight):
        eta = self.constraint_handling
        if eta == 0:
            if candidate.cv <= 0.0 and incumbent.cv > 0.0:
                return True
            if candidate.cv > 0.0 and incumbent.cv <= 0.0:
                return False
            if candidate.cv > 0.0 and incumbent.cv > 0.0:
                return candidate.cv < incumbent.cv
            return self._scalar_fitness(candidate, weight) <= self._scalar_fitness(incumbent, weight)

        if eta == 1:
            if random.random() < 0.45:
                return candidate.cv < incumbent.cv
            return self._scalar_fitness(candidate, weight) <= self._scalar_fitness(incumbent, weight)

        epsilon = max(1e-8, 0.05 * math.exp(-self.gen / 50.0))
        cand_feasible = candidate.cv <= epsilon
        inc_feasible = incumbent.cv <= epsilon
        if cand_feasible and not inc_feasible:
            return True
        if not cand_feasible and inc_feasible:
            return False
        if not cand_feasible and not inc_feasible:
            return candidate.cv < incumbent.cv
        return self._scalar_fitness(candidate, weight) <= self._scalar_fitness(incumbent, weight)

    def _select_parent_indices(self, subproblem_idx):
        neighbor_ids = list(self.neighbors[subproblem_idx])
        if self.parent_select_op == 2:
            return random.sample(range(self.pop_size), 2)
        if self.parent_select_op == 1:
            sampled = random.sample(neighbor_ids, min(2, len(neighbor_ids)))
            if len(sampled) < 2:
                sampled = random.sample(range(self.pop_size), 2)
            return sampled
        return random.sample(neighbor_ids, 2) if len(neighbor_ids) >= 2 else random.sample(range(self.pop_size), 2)

    def _recombine(self, p1, p2):
        if random.random() >= self.xover_rate:
            return np.array(p1.gene, copy=True)
        if self.xover_op == 1:
            alpha = self.xover_alpha
            return alpha * p1.gene + (1.0 - alpha) * p2.gene
        mask = np.random.random(self.dim) < 0.5
        child = np.array(p1.gene, copy=True)
        child[mask] = p2.gene[mask]
        return child

    def _mutate(self, gene):
        child = np.array(gene, copy=True)
        if self.mutate_op == 1:
            mask = np.random.random(self.dim) < self.mutate_rate
            child[mask] = np.random.uniform(self.lb, self.ub, np.sum(mask))
        else:
            mask = np.random.random(self.dim) < self.mutate_rate
            child[mask] += np.random.normal(0.0, self.mutate_sigma * (self.ub - self.lb), np.sum(mask))
        return np.clip(child, self.lb, self.ub)

    def _update_archive(self):
        self.archive = nondominated_filter(self.archive + self.pop)

    def evolve(self, problem):
        self.gen += 1
        for i in range(self.pop_size):
            for _ in range(self.offspring_size):
                p1_idx, p2_idx = self._select_parent_indices(i)
                child = MOEADIndividual(self.dim, self.lb, self.ub)
                child.gene = self._mutate(self._recombine(self.pop[p1_idx], self.pop[p2_idx]))
                self._evaluate_individual(child, problem)

                update_ids = self.neighbors[i] if self.replacement_op != 2 else range(self.pop_size)
                for j in update_ids:
                    if self._compare(child, self.pop[j], self.weights[j]):
                        self.pop[j] = child
            if self.evaluation >= EVAL_TERMINATION:
                break
        self._update_archive()

    def optimize(self, problem, reference_front=None, run=1, total_runs=1, result_dir=None, record_data=False, display=False):
        if self.evaluation == 0:
            for individual in self.pop:
                self._evaluate_individual(individual, problem)
            self._update_archive()

        while self.evaluation < EVAL_TERMINATION:
            self.evolve(problem)

        feasible_front = [ind.objectives for ind in self.archive if ind.cv <= 0.0]
        if not feasible_front:
            feasible_front = [ind.objectives for ind in self.archive]
        igd = calculate_igd(feasible_front, reference_front)
        max_igd = igd if math.isfinite(igd) else float('inf')
        return igd, self.evaluation, max_igd
