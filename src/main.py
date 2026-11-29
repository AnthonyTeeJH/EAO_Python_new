# src/main.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import click
import yaml
from config.default_config import GA_CONFIG
from src.utils.logger import setup_logger
from src.utils.seed_control import SeedControl
from src.runner import Runner

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)

@click.command()
@click.option('--rounds', type=int, default=None, help='Adversarial rounds')
@click.option('--config', default=None, help='Config YAML file path')
@click.option('-d', '--debug', is_flag=True, help='Enable detailed debug progress output')
def main(rounds, config, debug):
    """EAO Framework Runner Entry Point"""
    cfg = GA_CONFIG.copy()
    
    # Merge custom config file if provided
    if config:
        custom = load_config(config)
        cfg.update(custom)
    
    from src.utils.mode_config import apply_mode_templates
    cfg = apply_mode_templates(cfg)
        
    # Override rounds if provided
    if rounds is not None:
        cfg['rounds'] = rounds

    # Override debugger state if flag is passed
    from src.utils.debugger import debugger
    if debug:
        debugger.enabled = True
    else:
        debugger.enabled = cfg.get('debug_mode', False)

    # Set seed
    if cfg.get('seed') is None:
        import random as rd
        cfg['seed'] = rd.randint(0, 1000000)
    
    seed_ctrl = SeedControl(cfg['seed'])
    seed_ctrl.set_seed()
    
    # Setup logger
    logger = setup_logger('main', 'logs/main.log')
    
    # Create runner and start adversarial evolution
    runner = Runner(cfg, logger)
    runner.run_adversarial(cfg['rounds'])

if __name__ == '__main__':
    main()
