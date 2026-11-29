# src/utils/mode_config.py
# Helpers for keeping solver/problem templates consistent with experiment mode.

VALID_MODES = ("single", "multi")


def apply_mode_templates(config):
    mode = config.get('mode', 'single')
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode '{mode}'. Expected one of {VALID_MODES}.")

    config.setdefault('solver', {})
    config.setdefault('problem', {})

    if mode == 'multi':
        config['solver']['template'] = 'moead'
        config['problem']['template'] = 'cmop'
    else:
        config['solver']['template'] = 'ga'
        config['problem']['template'] = 'composite'

    return config
