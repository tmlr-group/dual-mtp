"""Train a new model or a selected paper experiment through the shared launcher."""
import sys
from run_experiment import main

if __name__ == '__main__':
    sys.argv.insert(1, 'train')
    main()
