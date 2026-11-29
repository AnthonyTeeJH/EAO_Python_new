import os
import json
import yaml
from datetime import datetime

class Runner:
    def __init__(self, config, logger):
        from src.utils.mode_config import apply_mode_templates
        config = apply_mode_templates(config)
        self.config = config
        self.logger = logger

        # Seed control
        from src.utils.seed_control import SeedControl
        self.seed_ctrl = SeedControl(config['seed'])

        # Evaluator
        from src.evaluators.evaluator import Evaluator
        self.evaluator = Evaluator(config, self.seed_ctrl)

        # Generator classes
        from src.generators.solver_generator import SolverGenerator
        from src.generators.problem_generator import ProblemGenerator
        self.SolverGenerator = SolverGenerator
        self.ProblemGenerator = ProblemGenerator

    def run_adversarial(self, rounds: int):
        self.logger.info(f'Start adversarial co-evolution for {rounds} rounds')
        
        # Setup experiment output directory
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        result_dir = os.path.join(root_dir, "results", f"exp_{timestamp}")
        os.makedirs(result_dir, exist_ok=True)
        
        with open(os.path.join(result_dir, "config_dump.yaml"), "w") as f:
            yaml.dump(self.config, f)
            
        rounds_summary = []

        # Bootstrap: Provide a random solver to let the problem evolve against it initially
        from src.models.solver_chromosome import SolverChromosome
        from src.models.moead_solver_chromosome import MOEADSolverChromosome
        solver_cls = MOEADSolverChromosome if self.config['solver'].get('template') == 'moead' else SolverChromosome
        best_solver = solver_cls(self.config['solver'])
        self.logger.info(f'Initial random solver gene: {best_solver.gene}')

        # Iterative rounds
        try:
            for r in range(1, rounds + 1):
                self.logger.info(f'=== Round {r} ===')

                # Initialize generators fresh for each round
                solver_generator = self.SolverGenerator(self.config['solver'], self.evaluator, self.logger)
                problem_generator = self.ProblemGenerator(self.config['problem'], self.evaluator, self.logger)

                # 1. Problem optimization
                self.logger.info('Currently Optimizing: Problem')
                problem_generator.set_solver(best_solver)
                best_problem = problem_generator.optimize()
                
                if hasattr(best_problem, 'get_phi_dict'):
                    self.logger.info(f'Best CMOP problem phi: {best_problem.get_phi_dict()}')
                else:
                    # Extract clean indices for console logging only
                    from src.models.problem_chromosome import TOTAL_FUNCTIONS
                    sel_num, _, _, _ = best_problem.get_problem_dimensions()
                    total_functions = TOTAL_FUNCTIONS
                    log_gene = [max(-1, min(total_functions - 1, int(round(g)))) for g in best_problem.gene[:sel_num]]
                    self.logger.info(f'Best problem gene (functions): {log_gene}')

                # 2. Solver optimization
                self.logger.info('Currently Optimizing: Solver')
                solver_generator.set_problem(best_problem)
                best_solver = solver_generator.optimize()
                self.logger.info(f'Best solver gene: {best_solver.gene}')
                
                # Export round records
                rounds_summary.append({
                    'round': r,
                    'best_problem_gene': best_problem.gene,
                    'best_problem_fitness': best_problem.fitness,
                    'best_solver_gene': best_solver.gene,
                    'best_solver_fitness': best_solver.fitness
                })
                with open(os.path.join(result_dir, "rounds_summary.json"), "w") as f:
                    json.dump(rounds_summary, f, indent=4)
                    
                with open(os.path.join(result_dir, f"round_{r}_problem_generation_history.json"), "w") as f:
                    json.dump(problem_generator.history, f, indent=4)
                    
                with open(os.path.join(result_dir, f"round_{r}_solver_generation_history.json"), "w") as f:
                    json.dump(solver_generator.history, f, indent=4)

            self.logger.info('Adversarial co-evolution completed')
        except KeyboardInterrupt:
            self.logger.warning("\n[KeyboardInterrupt] User aborted the process. Terminating parallel workers forcefully...")
            self.evaluator.close(force=True)
            import sys
            sys.exit(130)
        finally:
            self.evaluator.close()
