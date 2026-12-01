"""Shared helpers for the test suite: repo paths and loading experiment scripts whose folder names start with digits."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'experiments'


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exp25():
    """Experiment 25 builds the input table (fire history + lightning) and the label for every hexagon-day."""
    return load_module(EXP / '25_exp_snpp_lightning_2024/run_experiment.py', 'exp25')
