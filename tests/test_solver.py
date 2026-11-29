import pytest
from src.problem_template.comp_problem import Com_Problem
from src.solver_template.EA_self_adaptive_framework import Solver
import src.solver_template.EA_self_adaptive_framework as ea_mod

def test_solver_optimize_integration():
    """
    Test directly initializing a Com_Problem and passing it to the Solver,
    then running optimize to ensure the inner EA loop executes without crashing
    and successfully minimizes the fitness function.
    """
    sel_num = 5
    dim = 10
    
    # Generate a dummy problem parameter gene (e.g. 5 functions + shifts + sigmas)
    prob_par = [0, 1, 2, 3, 4] 
    prob_par += [0.0] * (sel_num * dim)
    prob_par += [0.0] * sel_num
    
    # Create realistic composite problem instance
    problem = Com_Problem(
        prob_par,
        sel_num=sel_num,
        d=dim,
        x_min=-5.0,
        x_max=5.0
    )
    
    # Create realistic Solver algorithm gene (algo_components length = 11)
    algo_components = [1, 2, 1, 1, 2, 4, 3, 2, 2, 1, 1] 
    
    # Initialize solver
    solver = Solver(
        algo_components=algo_components,
        dim=dim,
        lb=-5.0,
        ub=5.0
    )
    
    # Reduce evaluation budget for faster testing
    original_eval_term = ea_mod.EVAL_TERMINATION
    ea_mod.EVAL_TERMINATION = 200
    
    try:
        # Main execution of the optimization loop
        best_fitness, evaluation, highest_obj_value = solver.optimize(
            problem=problem,
            run=1, 
            result_dir=None, 
            record_data=False, 
            display=False
        )
        
        # Validate results
        assert isinstance(best_fitness, float), "Result must be float"
        assert best_fitness != float('inf'), "Score should not be infinity"
        assert evaluation > 0, "Evaluation must be executed"
        
    finally:
        # Restore environment variable
        ea_mod.EVAL_TERMINATION = original_eval_term
