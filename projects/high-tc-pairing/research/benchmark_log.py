"""Progress reporting for long numerical runs."""

import sys


def report(*values: object) -> None:
    sys.stdout.write(" ".join(map(str, values)) + "\n")
    sys.stdout.flush()
