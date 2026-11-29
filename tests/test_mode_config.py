import pytest

from src.utils.mode_config import apply_mode_templates


def test_single_mode_selects_single_objective_templates():
    config = {'mode': 'single', 'solver': {}, 'problem': {}}

    apply_mode_templates(config)

    assert config['solver']['template'] == 'ga'
    assert config['problem']['template'] == 'composite'


def test_multi_mode_selects_multi_objective_templates():
    config = {'mode': 'multi', 'solver': {}, 'problem': {}}

    apply_mode_templates(config)

    assert config['solver']['template'] == 'moead'
    assert config['problem']['template'] == 'cmop'


def test_invalid_mode_raises():
    with pytest.raises(ValueError):
        apply_mode_templates({'mode': 'unknown'})
