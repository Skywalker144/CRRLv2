"""Run a development arena from a checkout."""
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/'python'),str(root)]

from crrl.arena_report import main

if __name__ == '__main__':
    main()
