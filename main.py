"""Exact 0/1 knapsack solver (Python 3.13, standard library only).

Reads one batch file from the input mount and writes one answer line
per case to the output mount.  The mounts are /input and /output in
the grading container; on the process driver the same directories are
handed over through MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, so those
variables win when set.  Standard input is closed and standard output
is not read by the grader, so the file interface is the real one (a
stdin/stdout fallback is kept only for local manual runs).

Input format: first line T, then per case a line "N W", then N lines
"weight value".  Every answer is the exact optimal total value.

Per case the solver picks the cheapest exact method the case admits:
  * everything fits          -> sum of the values
  * small n                  -> meet in the middle
  * small n * W              -> DP over capacity (list-comprehension DP)
  * small n * total value    -> DP over value (min weight per value)
  * otherwise                -> Pareto-frontier DP (safety net; the
                                rules guarantee one of the four bounds
                                above holds, so this is unreachable
                                on conforming inputs)

Method selection is by estimated work, not by bound order.  With n
usable items, capacity W and total value V, the capacity DP costs
about n*W list-comprehension steps and the value DP about n*V, while
meet in the middle costs about 2**(n/2) subset steps plus a sort, so
the solver compares those three numbers and runs the cheapest.  A
case whose usable items all fit is answered by summation before any
DP is considered, which is what makes the 15,000-item batches cheap.
The two DPs are written as slice assignments driven by a single list
comprehension per item (dp[w:] = [max(dp[c], dp[c-w]+v) ...]) rather
than textbook index loops, because on CPython that form runs several
times faster, and speed is the score once correctness is settled.
Meet in the middle enumerates each half's subsets, prunes each half
to its Pareto frontier (sorted by weight, strictly increasing value),
then binary-searches the other half for the best complement.

Only usable items (weight <= W, value > 0) are considered.  No item is
ever dropped as "dominated": dropping an item that another item
dominates is unsound for 0/1 knapsack (an optimal solution can take
both), so the solver relies on the DP / meet-in-the-middle bounds
instead.
"""

import os
import sys
from bisect import bisect_right

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")


def solve_capacity(items, W):
    """DP over capacity: dp[c] = best value with total weight <= c."""
    dp = [0] * (W + 1)
    for w, v in items:
        seg = dp[w:]
        dp[w:] = [a if a >= b + v else b + v for a, b in zip(seg, dp)]
    return dp[W]


def solve_value(items, W, total_value):
    """DP over value: dp[x] = minimum weight achieving value x."""
    INF = 1 << 62
    dp = [INF] * (total_value + 1)
    dp[0] = 0
    for w, v in items:
        seg = dp[v:]
        dp[v:] = [a if a <= b + w else b + w for a, b in zip(seg, dp)]
    x = total_value
    while x and dp[x] > W:
        x -= 1
    return x


def _subsets(half, W):
    pairs = [(0, 0)]
    for w, v in half:
        pairs += [(a + w, b + v) for a, b in pairs if a + w <= W]
    return pairs


def _prune(pairs):
    # Keep, per weight, only pairs no other pair beats: sorted by
    # weight ascending (value descending on ties), keep strictly
    # increasing values.
    pairs.sort(key=lambda p: (p[0], -p[1]))
    out = []
    best = -1
    for w, v in pairs:
        if v > best:
            best = v
            out.append((w, v))
    return out


def solve_mitm(items, W):
    h = len(items) // 2
    left = _prune(_subsets(items[:h], W))
    right = _prune(_subsets(items[h:], W))
    if len(left) > len(right):
        left, right = right, left
    rw = [p[0] for p in right]
    rv = [p[1] for p in right]
    best = 0
    for w, v in left:
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            tot = v + rv[i]
            if tot > best:
                best = tot
    return best


def solve_frontier(items, W):
    """Pareto-frontier DP: frontier of (weight, value) pairs no other
    pair beats.  Exact for any input; used only as a safety net."""
    frontier = [(0, 0)]
    for w, v in items:
        add = [(a + w, b + v) for a, b in frontier if a + w <= W]
        merged = sorted(frontier + add, key=lambda p: (p[0], -p[1]))
        out = []
        best = -1
        for a, b in merged:
            if b > best:
                best = b
                out.append((a, b))
        frontier = out
    return frontier[-1][1] if frontier else 0


def solve_case(items, W):
    usable = []
    total_w = 0
    total_v = 0
    for w, v in items:
        if w <= W and v > 0:
            usable.append((w, v))
            total_w += w
            total_v += v
    if not usable:
        return 0
    if total_w <= W:
        return total_v
    n = len(usable)
    cap_cost = n * W
    val_cost = n * total_v
    if n <= 30:
        # Meet in the middle costs about 2**(n/2) subset steps.
        mitm_cost = 1 << (n // 2 + 2)
        if mitm_cost <= cap_cost and mitm_cost <= val_cost:
            return solve_mitm(usable, W)
    if cap_cost > 2000000 and val_cost > 2000000:
        return solve_frontier(usable, W)
    if cap_cost <= val_cost:
        return solve_capacity(usable, W)
    return solve_value(usable, W, total_v)


def solve_text(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    t = nums[0]
    idx = 1
    out = []
    for _ in range(t):
        n = nums[idx]
        W = nums[idx + 1]
        idx += 2
        items = list(zip(nums[idx:idx + 2 * n:2], nums[idx + 1:idx + 2 * n:2]))
        idx += 2 * n
        out.append(str(solve_case(items, W)))
    return "\n".join(out) + ("\n" if out else "")


def main():
    if os.path.isdir(INPUT_DIR):
        names = sorted(n for n in os.listdir(INPUT_DIR) if n.endswith(".in"))
        if names:
            name = names[0]
            stem = name[:-3]
            with open(os.path.join(INPUT_DIR, name), "rb") as f:
                data = f.read()
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            with open(os.path.join(OUTPUT_DIR, stem + ".out"), "w") as f:
                f.write(solve_text(data))
            return
    data = sys.stdin.buffer.read()
    sys.stdout.write(solve_text(data))


if __name__ == "__main__":
    main()
