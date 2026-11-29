# config/default_config.py
# Centralized GA configuration.
# Single-objective experiment settings from paper Table III and Section IV-A1.

GA_CONFIG = {
    'mode': 'single',
    'solver': {
        'pop_size': 20,
        'generations': 30,
        'k_tournament': 4,
        'crossover_rate': 0.9,
        'mutation_rate': 1.0 / 11,  # 1/l: 11 solver-configuration genes
        'repeat': 10
    },
    'problem': {
        'pop_size': 30,
        'generations': 50,
        'k_tournament': 2,
        'crossover_rate': 0.9,
        'xover_alpha': 0.8,
        'mutation_rate': 1.0 / 60,  # 1/l: 5 function IDs + 50 shifts + 5 log-sigmas
        'repeat': 10
    },
    'seed': None,
    'rounds': 7,
    'use_parallel': True,
    'n_workers': 20,
    'max_retries': 3,
    'debug_mode': False
}
