# src/operators/mutation.py
# Mutation operator wrapper

def mutate(child, config):
    """
    Wrapper to call the chromosome specific mutate.
    """
    return child.mutate(config)
