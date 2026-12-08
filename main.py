"""Exact 0/1 knapsack solver — fastest-solver-wins entry.

Reads a batch of cases from /input/<id>.in, writes one answer per case to
/output/<id>.out.  Python 3.13, standard library only.

Method, chosen per case (cheapest exact method that applies):
  * drop items heavier than W and items of value 0; if everything usable
    fits, the answer is the sum of the values;
  * packed-integer (SWAR) DP over capacities when n*(W+1) is small;
  * packed-integer (SWAR) DP over values when n*(sum of values) is small;
  * meet-in-the-middle (Horowitz-Sahni) when n <= 30;
  * a Pareto-frontier scan as a safety net.

The packed DP stores one lane per capacity (or per value) inside a single
Python int, so one big-int operation updates every lane at once.  Each lane
keeps a guard bit at its top; a lane-wise max/min is done with a guarded
subtraction, which never borrows across lanes:

    D  = (A | HIGH) - B        # top bit of a lane is set iff A >= B there
    M  = D & HIGH
    M2 = M - (M >> (B-1))     # low bits of the lane set iff A >= B
    max(A,B) = B + (D & M2)    # min(A,B) = A - (D & M2)

All lane values stay below 2**(B-1), so no lane ever carries into the next.
"""

from bisect import bisect_right


def dp_cap(us, W, sv):
    """Packed DP over capacities.  Lane c = best value with weight <= c."""
    B = sv.bit_length() + 1
    k = B - 1
    lanes = W + 1
    ONES = ((1 << (lanes * B)) - 1) // ((1 << B) - 1)
    HIGH = ONES << k
    HIMASK = (1 << (lanes * B)) - 1
    LMASK = (1 << B) - 1
    dp = 0
    for w, v in us:
        C = ((dp + v * ONES) << (w * B)) & HIMASK
        D = (dp | HIGH) - C
        M = D & HIGH
        dp = C + (D & (M - (M >> k)))
    return (dp >> (W * B)) & LMASK


def dp_val(us, W, sv, sw):
    """Packed DP over values.  Lane v = min weight achieving value v.

    Unreachable lanes hold INF, chosen larger than any real total weight
    yet small enough that INF + max item weight stays below the guard bit.
    """
    MW = sw if sw > W else W
    k = MW.bit_length()
    B = k + 2
    g = k + 1
    lanes = sv + 1
    ONES = ((1 << (lanes * B)) - 1) // ((1 << B) - 1)
    HIGH = ONES << g
    HIMASK = (1 << (lanes * B)) - 1
    maxw = 0
    for w, v in us:
        if w > maxw:
            maxw = w
    INF = (1 << g) - 1 - maxw
    INFONES = INF * ONES  # INF in every lane, for masking shifted-in lanes
    dp = INF * ONES - INF  # every lane INF except lane 0, which is 0
    for w, v in us:
        # Lanes below v are shifted in as 0; min() would wrongly take
        # them, so fill them with INF first.
        C = (((dp + w * ONES) << (v * B)) & HIMASK) | (INFONES & ((1 << (v * B)) - 1))
        D = (dp | HIGH) - C
        M = D & HIGH
        dp = dp - (D & (M - (M >> g)))
    # Largest value lane whose min weight is <= W.  Per lane, the guard
    # bit of (dp | HIGH) - (W+1)*ONES is set iff dp[v] >= W+1; CLEAR
    # keeps exactly the lanes with dp[v] <= W, one bit per lane top, so
    # its highest set bit sits in the answer's lane.
    T = (dp | HIGH) - (W + 1) * ONES
    CLEAR = (~(T & HIGH)) & HIGH
    return (CLEAR.bit_length() - 1 - g) // B


def mitm(us, W):
    """Meet in the middle (Horowitz-Sahni) for n <= 30."""
    h = len(us) // 2
    left = [(0, 0)]
    for wi, vi in us[:h]:
        left += [(w + wi, v + vi) for w, v in left if w + wi <= W]
    left.sort(key=lambda p: (p[0], -p[1]))
    ws = []
    vs = []
    best = -1
    for w, v in left:
        if v > best:
            best = v
            ws.append(w)
            vs.append(v)
    right = [(0, 0)]
    for wi, vi in us[h:]:
        right += [(w + wi, v + vi) for w, v in right if w + wi <= W]
    ans = 0
    br = bisect_right
    for w2, v2 in right:
        i = br(ws, W - w2) - 1
        if i >= 0:
            t = v2 + vs[i]
            if t > ans:
                ans = t
    return ans


def pareto(us, W):
    """Pareto-frontier scan. Safety net only; the four bounds above make
    it unreachable on any case the task promises."""
    fr = [(0, 0)]
    for wi, vi in us:
        cand = [(w + wi, v + vi) for w, v in fr if w + wi <= W]
        mg = sorted(fr + cand, key=lambda p: (p[0], -p[1]))
        nf = []
        best = -1
        for w, v in mg:
            if v > best:
                best = v
                nf.append((w, v))
        fr = nf
    return fr[-1][1] if fr else 0


def solve_case(nums, p, n, W):
    """Solve one case; its items are the 2*n ints starting at nums[p]."""
    if W <= 0 or n <= 0:
        return 0
    us = []
    sw = 0
    sv = 0
    ws = nums[p:p + 2 * n:2]
    vs = nums[p + 1:p + 2 * n:2]
    for w, v in zip(ws, vs):
        if w <= W and v:
            us.append((w, v))
            sw += w
            sv += v
    if not us:
        return 0
    if sw <= W:
        return sv
    n = len(us)
    cap_ok = n * (W + 1) <= 2000000
    val_ok = n * (sv + 1) <= 2000000
    if cap_ok and val_ok:
        if (W + 1) * (sv.bit_length() + 1) <= (sv + 1) * (max(sw, W).bit_length() + 2):
            return dp_cap(us, W, sv)
        return dp_val(us, W, sv, sw)
    if cap_ok:
        return dp_cap(us, W, sv)
    if val_ok:
        return dp_val(us, W, sv, sw)
    if n <= 30:
        return mitm(us, W)
    return pareto(us, W)


def main():
    import glob
    import os
    # The sandbox names the mounts in the environment: MAKEFUN_INPUT_DIR
    # is /input in the grader and the host directory on the process
    # driver, and likewise MAKEFUN_OUTPUT_DIR for /output.  Default to
    # the container paths when the variables are absent.
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    ins = glob.glob(os.path.join(in_dir, '*.in'))
    os.makedirs(out_dir, exist_ok=True)
    for path in ins:
        with open(path, 'rb') as f:
            data = f.read()
        nums = list(map(int, data.split()))
        t = nums[0]
        p = 1
        out = []
        ap = out.append
        for _ in range(t):
            n = nums[p]
            W = nums[p + 1]
            p += 2
            ap(str(solve_case(nums, p, n, W)))
            p += 2 * n
        stem = os.path.splitext(os.path.basename(path))[0]
        with open(os.path.join(out_dir, stem + '.out'), 'wb') as f:
            f.write(('\n'.join(out) + '\n').encode())


if __name__ == '__main__':
    main()
