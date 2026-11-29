# src/operators/crossover.py
# Crossver operator wrapper

def crossover(p1, p2, config):
    """
    Wrapper to call the chromosome specific crossover.
    """
    return p1.crossover(p2, config)
