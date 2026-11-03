"""Evaluate a checkpoint using a paper protocol."""
import sys
from run_experiment import main

if __name__ == "__main__":
    sys.argv.insert(1, "evaluate")
    main()
