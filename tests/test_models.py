import pytest
from src.models.solver_chromosome import SolverChromosome
from src.models.moead_solver_chromosome import MOEADSolverChromosome
from src.models.problem_chromosome import (
    DIM,
    LB,
    SEL_NUM,
    SIGMA_MAX,
    SIGMA_MIN,
    TOTAL_FUNCTIONS,
    UB,
    ProblemChromosome,
)
from src.models.cmop_problem_chromosome import CMOPProblemChromosome

def test_solver_chromosome_initialization(ga_config):
    chrom = SolverChromosome(ga_config)
    assert len(chrom.gene) == 11
    assert chrom.fitness is None
    assert chrom.id is not None

def test_moead_solver_chromosome_initialization(ga_config):
    chrom = MOEADSolverChromosome(ga_config)
    assert len(chrom.gene) == 12
    assert chrom.solver_template == "moead"
    assert chrom.fitness is None
    assert chrom.id is not None

def test_moead_solver_chromosome_genetic_ops(ga_config):
    ga_config = dict(ga_config)
    ga_config['crossover_rate'] = 1.0
    ga_config['mutation_rate'] = 1.0
    first = MOEADSolverChromosome(ga_config)
    second = MOEADSolverChromosome(ga_config)

    child1, child2 = first.crossover(second, ga_config)
    child1.mutate(ga_config)
    child2.mutate(ga_config)

    for child in (child1, child2):
        parsed = child.get_parsed_gene()
        assert len(parsed) == 12
        assert parsed[11] in (0, 1, 2)

def test_problem_chromosome_initialization(ga_config):
    chrom = ProblemChromosome(ga_config)
    # len(sel_funs) + len(shifts) + len(sigmas) = 5 + 50 + 5 = 60
    assert len(chrom.gene) == 60
    assert chrom.fitness is None
    assert chrom.id is not None

def test_cmop_problem_chromosome_initialization():
    chrom = CMOPProblemChromosome({})
    phi = chrom.get_phi_dict()

    assert len(chrom.gene) == 8
    assert chrom.problem_template == "cmop"
    assert phi['K'] in (0, 1)
    assert 0 <= phi['P'] <= 3
    assert 0 <= phi['Q'] <= 5
    assert phi['e'] > phi['d']

def test_cmop_problem_chromosome_genetic_ops():
    config = {
        'crossover_rate': 1.0,
        'mutation_rate': 1.0,
    }
    first = CMOPProblemChromosome(config)
    second = CMOPProblemChromosome(config)

    child1, child2 = first.crossover(second, config)
    child1.mutate(config)
    child2.mutate(config)

    for child in (child1, child2):
        phi = child.get_phi_dict()
        assert len(child.get_parsed_gene()) == 8
        assert phi['e'] > phi['d']

def test_problem_chromosome_uses_model_defaults():
    chrom = ProblemChromosome({})

    assert len(chrom.gene) == SEL_NUM + SEL_NUM * DIM + SEL_NUM
    assert chrom.get_problem_dimensions() == (SEL_NUM, DIM, LB, UB)
    assert all(-1 <= val <= TOTAL_FUNCTIONS - 1 for val in chrom.gene[:SEL_NUM])
    assert any(val != -1 for val in chrom.gene[:SEL_NUM])
    assert all(LB <= val <= UB for val in chrom.gene[SEL_NUM:SEL_NUM + SEL_NUM * DIM])
    assert all(SIGMA_MIN <= val <= SIGMA_MAX for val in chrom.gene[-SEL_NUM:])

def test_problem_chromosome_custom_config_genetic_ops():
    config = {
        'crossover_rate': 1.0,
        'mutation_rate': 1.0,
    }
    first = ProblemChromosome(config)
    second = ProblemChromosome(config)

    child1, child2 = first.crossover(second, config)
    child1.mutate(config)
    child2.mutate(config)

    for child in (child1, child2):
        assert len(child.gene) == SEL_NUM + SEL_NUM * DIM + SEL_NUM
        assert len(child.get_parsed_gene()) == len(child.gene)
        assert any(val != -1 for val in child.get_parsed_gene()[:SEL_NUM])
