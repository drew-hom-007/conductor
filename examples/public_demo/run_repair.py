"""Repair every case from a QC run's findings, then re-check it.

Kept for old commands; same as: conductor repair ... (see `conductor repair --help`).
"""

import sys

from conductor.cli import main

if __name__ == "__main__":
    main(["repair", *sys.argv[1:]])
