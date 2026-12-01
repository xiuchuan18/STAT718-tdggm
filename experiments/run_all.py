"""Master runner to reproduce all tables and figures for the STAT 718 TDGGM project."""

from __future__ import annotations

import time

from exp1_algorithmic import run_exp1
from exp2_statistical import run_exp2
from exp3_limitations import run_exp3


def main():
    t0 = time.perf_counter()
    run_exp1()
    run_exp2()
    run_exp3()
    print(f"\nAll streamlined experiments completed in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
