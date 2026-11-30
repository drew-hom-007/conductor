"""Score a QC run (and its repair folders) against the answer keys.

Kept for old commands; same as: conductor score ... (see `conductor score --help`).
"""

import sys

from conductor.cli import main

if __name__ == "__main__":
    main(["score", *sys.argv[1:]])
