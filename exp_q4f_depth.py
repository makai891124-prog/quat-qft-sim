"""Q4-F supplement: approach of the random-circuit collision probability to Porter-Thomas versus depth.

Same circuit family as exp_q4_fold.sec_f (Haar unit quaternions on every qubit + CZ brickwork), n = 20,
four seeds per depth.  Shows that the 0.2 % excess seen at n = 26 (depth 2n) is the finite-depth
anticoncentration correction, not a floating-point effect.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_q4_fold import haar_quats  # noqa: E402
from qsv import QuatSV, cuda_sync  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"


def main():
    n = 20
    t0 = time.time()
    rows = []
    for depth in (10, 20, 30, 40, 80):
        vals = []
        for seed in range(4):
            rng = np.random.default_rng(1000 + seed)
            sv = QuatSV(n, "fp64")
            for d in range(depth):
                qs = haar_quats(rng, n)
                for j in range(n):
                    sv.apply(j, qs[j])
                for j in range(d % 2, n - 1, 2):
                    sv.cz(j, j + 1)
            p = sv.probabilities()
            vals.append(float((2 ** n) * torch.sum(p * p)) / (2 * 2 ** n / (2 ** n + 1)))
        rows.append({"n": n, "depth": depth, "collision/PT": vals, "mean": float(np.mean(vals)),
                     "haar_single_state_std": math.sqrt(20 / 2 ** n)})
        print(f"n={n} depth={depth:3d} collision/PT mean={np.mean(vals):.5f} min={min(vals):.5f} max={max(vals):.5f}"
              f"  Haar single-state std ~ {math.sqrt(20 / 2 ** n):.1e}", flush=True)
    cuda_sync()
    out = {"rows": rows, "runtime_s": time.time() - t0}
    with open(OUT / "q4f_depth.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"done {out['runtime_s']:.1f}s")


if __name__ == "__main__":
    main()
