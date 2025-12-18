#!/usr/bin/env python3
"""
Written 12/2025 by ChatGPT5.2 with help from J. Taipale
ICadjust.py

Calibrate PWMs by exponentiating columns: p' ∝ p^alpha (renormalized per column),
to match **TOTAL information content** (IC) across the motif (sum over columns).

Usage:
  # Just compute ICs (still writes outputs as requested)
  ic_calibrate_pwm.py -c pwm1.pfm [pwm2.pfm] [target_total_bits]

  # Adjust pwm2 to match pwm1 TOTAL IC (default if 2 PFMs and no numeric target)
  ic_calibrate_pwm.py pwm1.pfm pwm2.pfm

  # Adjust BOTH to target TOTAL IC in bits (numeric last arg)
  ic_calibrate_pwm.py pwm1.pfm 7.65
  ic_calibrate_pwm.py pwm1.pfm pwm2.pfm 7.65

Notes:
- Input .pfm: 4 rows (A,C,G,T), columns are counts or probabilities.
- IC per column: IC_col = 2 - H(p), H(p) = -sum p log2 p.
- TOTAL IC: IC_total = sum over columns IC_col.
- Outputs are ALWAYS written, even in -c mode, even if unchanged.
- Output filenames: <basename>_IC7_65.pfm (two decimals, '.'->'_', always present).
"""

from __future__ import annotations
import argparse
import os
import re
import sys
from typing import Tuple, Optional, List

import numpy as np

EPS = 1e-12


def read_pfm(path: str) -> np.ndarray:
    """Read a 4xL matrix from a .pfm-like file (tab/space separated)."""
    rows: List[List[float]] = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = re.split(r"[\t\s]+", line)
            rows.append([float(x) for x in parts])
    if len(rows) != 4:
        raise ValueError(f"{path}: expected 4 rows (A,C,G,T), got {len(rows)}")
    Ls = {len(r) for r in rows}
    if len(Ls) != 1:
        raise ValueError(f"{path}: rows have different lengths: {sorted(Ls)}")
    return np.array(rows, dtype=np.float64)


def to_probs(mat: np.ndarray) -> np.ndarray:
    """Convert counts or probs to probs per column."""
    colsum = mat.sum(axis=0, keepdims=True)
    colsum = np.where(colsum <= 0, 1.0, colsum)
    p = mat / colsum
    # clamp away exact 0/1 for stability
    p = np.clip(p, EPS, 1.0)
    p = p / p.sum(axis=0, keepdims=True)
    return p


def information_content_total(p: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Return per-column IC (bits) and TOTAL IC (sum across columns, bits).
    p is 4xL probabilities.
    IC_col = 2 - H(p_col), H = -sum p log2 p
    """
    p = np.clip(p, EPS, 1.0)
    p = p / p.sum(axis=0, keepdims=True)
    H = -(p * (np.log(p) / np.log(2.0))).sum(axis=0)  # bits per column
    ic_col = 2.0 - H                                  # bits per column
    ic_total = float(np.sum(ic_col))                  # TOTAL bits across motif
    return ic_col, ic_total


def apply_exponent(p: np.ndarray, alpha: float) -> np.ndarray:
    """Apply p' ∝ p^alpha per column."""
    p = np.clip(p, EPS, 1.0)
    q = np.power(p, alpha)
    qsum = q.sum(axis=0, keepdims=True)
    qsum = np.where(qsum <= 0, 1.0, qsum)
    q = q / qsum
    q = np.clip(q, EPS, 1.0)
    q = q / q.sum(axis=0, keepdims=True)
    return q


def total_ic_after_alpha(p: np.ndarray, alpha: float) -> float:
    q = apply_exponent(p, alpha)
    _, ic_total = information_content_total(q)
    return ic_total


def find_alpha_for_target_total_ic(
    p: np.ndarray,
    target_total_ic: float,
    alpha_lo: float = 1e-3,
    alpha_hi: float = 200.0,
    tol: float = 1e-6,
    max_iter: int = 80,
) -> float:
    """
    Find alpha such that TOTAL IC(p^alpha) == target_total_ic, using bisection.
    Since TOTAL IC is monotonic in alpha for typical non-uniform PWMs,
    bisection is stable.

    If target is outside achievable range on [alpha_lo, alpha_hi], clamp.
    """
    ic_lo = total_ic_after_alpha(p, alpha_lo)
    ic_hi = total_ic_after_alpha(p, alpha_hi)

    if target_total_ic <= ic_lo + 1e-12:
        return alpha_lo
    if target_total_ic >= ic_hi - 1e-12:
        return alpha_hi

    lo, hi = alpha_lo, alpha_hi
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        ic_mid = total_ic_after_alpha(p, mid)
        if abs(ic_mid - target_total_ic) <= tol:
            return mid
        if ic_mid < target_total_ic:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def format_ic_suffix(ic: float) -> str:
    """IC suffix with two decimals, '.' -> '_'."""
    s = f"{ic:.2f}".replace(".", "_")
    return f"IC{s}"


def out_path_with_ic(in_path: str, ic: float) -> str:
    base = os.path.basename(in_path)
    root, _ext = os.path.splitext(base)
    suffix = format_ic_suffix(ic)
    return f"{root}_{suffix}.pfm"


def write_pfm_probs(p: np.ndarray, out_path: str) -> None:
    """Write probabilities in 4 rows, tab-separated."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        for r in range(4):
            f.write("\t".join(f"{x:.8f}" for x in p[r, :]) + "\n")


def is_number_token(s: str) -> bool:
    try:
        float(s)
        return True
    except Exception:
        return False


def parse_args(argv: List[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument(
        "-c", "--calc-only", action="store_true",
        help="Only calculate ICs (still writes outputs)."
    )
    ap.add_argument(
        "rest", nargs="+",
        help="One or two .pfm paths, optionally followed by a numeric target TOTAL IC (bits)."
    )
    return ap.parse_args(argv)


def main(argv: List[str]) -> int:
    args = parse_args(argv)

    rest = args.rest[:]
    target_total_ic: Optional[float] = None

    # If last token is numeric, treat as target TOTAL IC (bits)
    if rest and is_number_token(rest[-1]):
        target_total_ic = float(rest.pop(-1))

    if not rest:
        raise ValueError("Need at least one .pfm path.")
    if len(rest) > 2:
        raise ValueError("Provide at most two .pfm paths (plus optional numeric target).")

    pfm1_path = rest[0]
    pfm2_path = rest[1] if len(rest) == 2 else None

    # Load and compute ORIGINAL total ICs
    p1 = to_probs(read_pfm(pfm1_path))
    _ic1_cols, ic1_total = information_content_total(p1)

    if pfm2_path is not None:
        p2 = to_probs(read_pfm(pfm2_path))
        _ic2_cols, ic2_total = information_content_total(p2)
    else:
        p2 = None
        ic2_total = None

    # Decide targets and alphas (all based on TOTAL IC)
    if target_total_ic is None:
        if pfm2_path is None:
            # Single PWM, no target: no adjustment, but still write output
            target_total_ic = ic1_total
            alpha1 = 1.0
            alpha2 = None
        else:
            # Two PWMs, no explicit target: adjust PWM2 to match PWM1 TOTAL IC
            target_total_ic = ic1_total
            alpha1 = 1.0
            alpha2 = 1.0 if args.calc_only else find_alpha_for_target_total_ic(p2, target_total_ic)
    else:
        # Numeric target provided: adjust BOTH to this TOTAL IC
        alpha1 = 1.0 if args.calc_only else find_alpha_for_target_total_ic(p1, target_total_ic)
        alpha2 = None
        if p2 is not None:
            alpha2 = 1.0 if args.calc_only else find_alpha_for_target_total_ic(p2, target_total_ic)

    # Apply exponent calibration
    if args.calc_only:
        p1_new = p1
        p2_new = p2 if p2 is not None else None
    else:
        p1_new = apply_exponent(p1, alpha1)
        p2_new = apply_exponent(p2, alpha2) if (p2 is not None and alpha2 is not None) else p2

    # Compute FINAL total ICs
    _ic1_cols_new, ic1_total_new = information_content_total(p1_new)
    if p2_new is not None:
        _ic2_cols_new, ic2_total_new = information_content_total(p2_new)
    else:
        ic2_total_new = None

    # Outputs (always)
    out1 = out_path_with_ic(pfm1_path, ic1_total_new)
    write_pfm_probs(p1_new, out1)

    out2 = None
    if pfm2_path is not None and p2_new is not None:
        out2 = out_path_with_ic(pfm2_path, ic2_total_new if ic2_total_new is not None else 0.0)
        write_pfm_probs(p2_new, out2)

    # Report (all TOTAL IC)
    print("=== IC report (TOTAL bits across motif) ===")
    print(f"PWM1: {pfm1_path}")
    print(f"  original TOTAL IC: {ic1_total:.6f}")
    if not args.calc_only:
        print(f"  alpha used       : {alpha1:.6f}")
    print(f"  final   TOTAL IC : {ic1_total_new:.6f}")
    print(f"  wrote            : {out1}")

    if pfm2_path is not None:
        print(f"\nPWM2: {pfm2_path}")
        print(f"  original TOTAL IC: {ic2_total:.6f}")
        if not args.calc_only:
            print(f"  alpha used       : {alpha2:.6f}")
        print(f"  final   TOTAL IC : {ic2_total_new:.6f}")
        print(f"  wrote            : {out2}")

    print(f"\nTarget TOTAL IC: {target_total_ic:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
