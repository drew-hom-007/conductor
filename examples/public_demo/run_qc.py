"""Run QC on every benchmark case (never reads the answer keys).

Kept for old commands; same as: conductor qc ... (see `conductor qc --help`).
"""

import sys

from conductor.cli import main

if __name__ == "__main__":
    main(["qc", *sys.argv[1:]])
