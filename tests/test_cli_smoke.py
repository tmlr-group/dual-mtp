"""Public commands render help without loading model weights."""
from pathlib import Path
import subprocess
import sys
import pytest


@pytest.mark.parametrize('script', ['train.py', 'evaluate.py', 'run_experiment.py', 'configuration.py'])
def test_command_help(script):
    path = Path(__file__).resolve().parents[1]/'scripts'/script
    result = subprocess.run([sys.executable, str(path), '--help'], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert '--experiment' in result.stdout
