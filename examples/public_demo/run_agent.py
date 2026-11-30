"""Hand the unsure cases of a QC run to an agent; repair the sure cases the standard way.

Kept for old commands; same as: conductor agent ... (see `conductor agent --help`).
"""

import sys

from conductor.cli import main

if __name__ == "__main__":
    main(["agent", *sys.argv[1:]])
