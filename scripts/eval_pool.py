"""Run the standalone pooled evaluation from a checkout."""
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/'python'), str(root)]

from crrlv2.eval_suite import main

if __name__ == '__main__':
    main()
