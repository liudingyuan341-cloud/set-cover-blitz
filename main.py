import os
import sys
import math
import random

sys.setrecursionlimit(10000)

# ---------------------------------------------------------------------------
# Exact minimum set cover (U <= 40, M <= 64), batch input.
#
# Method:
#   * reductions: dominated sets, forced (essential) sets, redundant
#     elements (incidence of f subset of incidence of e => e is covered
#     whenever f is), iterated;
#   * elements relabelled by (degree, conflict-set size, conflict set) so
#     the lowest set bit of the remaining mask is a minimum-degree
#     branching element and greedy packing picks good elements first;
#   * upper bound: 3 deterministic greedy variants (plain, rarity
#     weighted, dual weighted) + 8 noise greedy runs;
#   * lower bound: fractional packing (LP dual) weights from Nesterov
#     accelerated gradient ascent on the penalty function
#     sum(w) - (rho/2) * sum_sets max(0, sum_{e in set} w_e - 1)^2
#     with rho = 10, eta = 0.008, 24 iterations at the root, then
#     coordinate-ascent polishing to a feasible dual solution;
#   * iterative-deepening DFS (cover in <= K sets for K = LB, LB+1, ...)
#     with three node lower bounds (top-K set sizes, static dual weights
#     via 8-bit lookup tables, greedy packing) and a failure memo.
#     Root branch options are gain-sorted and domination-filtered;
#     deeper options are pre-sorted by set size.  When the UB-LB gap is
#     at least 3, the dual weights are re-optimised on each depth-1
#     residual (warm-started from the root weights, 20 iterations) and
#     the resulting tables are used in that subtree; on the public
#     examples unconditional depth-1 re-optimisation costs more than
#     the nodes it saves, hence the gap condition.
# ---------------------------------------------------------------------------


def reduce_inst(U, raw):
    """Return (base, alive_mask, sets) or None if uncoverable.

    base sets are forced into every cover; alive_mask is the set of
    elements still needing coverage; sets are restricted to alive_mask,
    deduplicated and with dominated sets removed.
    """
    full = (1 << U) - 1
    uni = 0
    for s in raw:
        uni |= s
    if uni != full:
        return None
    sets = list(set(raw))
    base = 0
    alive = full
    while True:
        sets = [s & alive for s in sets]
        sets = [s for s in sets if s]
        sets = list(set(sets))
        sets.sort(key=lambda s: -s.bit_count())
        keep = []
        for a in sets:
            dominated = False
            for b in keep:
                if not (a & ~b):
                    dominated = True
                    break
            if not dominated:
                keep.append(a)
        sets = keep
        if not alive:
            return base, alive, sets
        # element degrees and incidence masks (over set indices)
        deg = [0] * U
        inc = [0] * U
        for i, s in enumerate(sets):
            x = s
            while x:
                b = x & -x
                e = b.bit_length() - 1
                deg[e] += 1
                inc[e] |= 1 << i
                x ^= b
        # forced sets: elements covered by exactly one set
        forced_idx = 0
        x = alive
        while x:
            b = x & -x
            e = b.bit_length() - 1
            if deg[e] == 1:
                forced_idx |= inc[e]
            x ^= b
        if forced_idx:
            covered = 0
            while forced_idx:
                b = forced_idx & -forced_idx
                covered |= sets[b.bit_length() - 1]
                base += 1
                forced_idx ^= b
            alive &= ~covered
            if not alive:
                return base, alive, sets
            continue
        # redundant elements: some f != e with inc[f] subset of inc[e]
        elems = []
        x = alive
        while x:
            b = x & -x
            elems.append(b.bit_length() - 1)
            x ^= b
        elems.sort(key=lambda e: deg[e])
        redundant = 0
        for e in elems:
            ie = inc[e]
            de = deg[e]
            for f in elems:
                if deg[f] > de:
                    break
                if f != e and not (inc[f] & ~ie) and (inc[f] != ie or f < e):
                    redundant |= 1 << e
                    break
        if redundant:
            alive &= ~redundant
            if not alive:
                return base, alive, sets
            continue
        return base, alive, sets


def dual_weights(setlists, inclists, n, iters, w0=None, rho=10.0, eta=0.008):
    """Approximate fractional-packing (LP dual) weights.

    Maximise sum(w) subject to sum_{e in set} w_e <= 1 for every set,
    w >= 0, via Nesterov accelerated gradient ascent on the penalty
    function, then coordinate-ascent polishing and scaling so the
    returned weights are feasible (every set sum <= 1).  Hence
    sum_{e in rem} w_e is a valid lower bound on the number of sets
    needed to cover rem.
    """
    m = len(setlists)
    w = list(w0) if w0 is not None else [0.15] * n
    wp = list(w)
    for t in range(iters):
        beta = t / (t + 3.0)
        y = [a + beta * (a - b) for a, b in zip(w, wp)]
        v = [0.0] * m
        for j, l in enumerate(setlists):
            s = 0.0
            for i in l:
                s += y[i]
            if s > 1.0:
                v[j] = rho * (s - 1.0)
        wp = w
        w = [0.0] * n
        for i in range(n):
            g = 1.0
            for j in inclists[i]:
                g -= v[j]
            nv = y[i] + eta * g
            w[i] = nv if nv > 0.0 else 0.0
    # coordinate-ascent polish: raise/lower each w_i to its slack
    for _ in range(3):
        sums = [0.0] * m
        for j, l in enumerate(setlists):
            s = 0.0
            for i in l:
                s += w[i]
            sums[j] = s
        changed = False
        for i in range(n):
            slack = 1e100
            for j in inclists[i]:
                d = 1.0 - sums[j]
                if d < slack:
                    slack = d
            if slack > 1e-12 or slack < -1e-12:
                if w[i] + slack < 0.0:
                    slack = -w[i]
                if slack:
                    w[i] += slack
                    changed = True
                    for j in inclists[i]:
                        sums[j] += slack
        if not changed:
            break
    # scale down to strict feasibility
    mx = 1.0
    for l in setlists:
        s = 0.0
        for i in l:
            s += w[i]
        if s > mx:
            mx = s
    if mx > 1.0:
        w = [x / mx for x in w]
    return w


def make_tables(w, n):
    """8-bit chunk lookup tables for sum of w over a mask (n <= 40)."""
    tables = []
    for c in range(5):
        tab = [0.0]
        base = c * 8
        for bit in range(8):
            pos = base + bit
            wgt = w[pos] if pos < n else 0.0
            tab += [x + wgt for x in tab]
        tables.append(tab)
    return tables


def greedy_run(sets, setlists, inclists, full, dec, init, limit):
    scores = list(init)
    gains = [len(l) for l in setlists]
    rem = full
    cnt = 0
    while rem:
        j = scores.index(max(scores))
        s = sets[j]
        new = s & rem
        rem &= ~s
        cnt += 1
        if not rem:
            return cnt
        if cnt >= limit:
            return limit
        x = new
        while x:
            b = x & -x
            e = b.bit_length() - 1
            d = dec[e]
            for jj in inclists[e]:
                scores[jj] -= d
                gains[jj] -= 1
            x ^= b
    return cnt


def noise_greedy_run(sets, setlists, inclists, full, pool, limit):
    m = len(sets)
    factors = [0.5 + b * 0.00392156862745098 for b in pool[:m]]
    scores = [len(l) * f for l, f in zip(setlists, factors)]
    rem = full
    cnt = 0
    while rem:
        j = scores.index(max(scores))
        s = sets[j]
        new = s & rem
        rem &= ~s
        cnt += 1
        if not rem:
            return cnt
        if cnt >= limit:
            return limit
        x = new
        while x:
            b = x & -x
            e = b.bit_length() - 1
            for jj in inclists[e]:
                scores[jj] -= factors[jj]
            x ^= b
    return cnt


def solve_one(U, raw):
    if U == 0:
        return 0
    r = reduce_inst(U, raw)
    if r is None:
        return -1
    base, alive, sets = r
    if not alive:
        return base

    # --- relabel elements by (degree, conflict size, conflict set) ---
    elems = []
    x = alive
    while x:
        b = x & -x
        elems.append(b.bit_length() - 1)
        x ^= b
    deg = {}
    conflict_old = {}
    for e in elems:
        deg[e] = 0
        conflict_old[e] = 0
    for s in sets:
        x = s
        while x:
            b = x & -x
            e = b.bit_length() - 1
            deg[e] += 1
            conflict_old[e] |= s
            x ^= b
    elems.sort(key=lambda e: (deg[e], conflict_old[e].bit_count(),
                              conflict_old[e]))
    new = [0] * U
    for i, e in enumerate(elems):
        new[e] = i
    n = len(elems)
    full = (1 << n) - 1
    nsets = []
    for s in sets:
        mm = 0
        x = s
        while x:
            b = x & -x
            mm |= 1 << new[b.bit_length() - 1]
            x ^= b
        nsets.append(mm)
    nsets.sort(key=lambda s: -s.bit_count())
    sets = nsets

    setlists = []
    inclists = [[] for _ in range(n)]
    esets = [[] for _ in range(n)]
    for j, s in enumerate(sets):
        l = []
        x = s
        while x:
            b = x & -x
            e = b.bit_length() - 1
            l.append(e)
            inclists[e].append(j)
            esets[e].append(s)
            x ^= b
        setlists.append(tuple(l))
    inclists = [tuple(l) for l in inclists]
    conflict = [0] * n
    for e in range(n):
        mm = 0
        for s in esets[e]:
            mm |= s
        conflict[e] = mm
    sizes = sorted((len(l) for l in setlists), reverse=True)
    pref = [0]
    for s in sizes:
        pref.append(pref[-1] + s)

    # --- upper bounds: deterministic greedy variants ---
    big = n + 1
    ub = greedy_run(sets, setlists, inclists, full,
                    [1.0] * n, [float(len(l)) for l in setlists], big)
    rar = [1.0 / len(inclists[e]) for e in range(n)]
    init_rar = [sum(rar[e] for e in l) for l in setlists]
    ub = min(ub, greedy_run(sets, setlists, inclists, full,
                            rar, init_rar, ub))

    # --- lower bound: fractional packing (LP dual) ---
    w = dual_weights(setlists, inclists, n, 24)
    wsum = sum(w)
    lb = math.ceil(wsum - 1e-7)
    # size bound: fewest largest sets whose sizes add up to n
    k = 0
    while pref[k] < n:
        k += 1
    if k > lb:
        lb = k
    # packing bound
    avail = full
    pk = 0
    while avail:
        pk += 1
        avail &= ~conflict[(avail & -avail).bit_length() - 1]
    if pk > lb:
        lb = pk
    if lb >= ub:
        return base + ub

    # dual-weighted greedy + noise greedy
    dec_w = [x + 1e-9 for x in w]
    init_w = [sum(dec_w[e] for e in l) for l in setlists]
    ub = min(ub, greedy_run(sets, setlists, inclists, full,
                            dec_w, init_w, ub))
    if lb < ub:
        rng = random.Random(0xC0FFEE ^ (n << 7) ^ len(sets) ^ sets[0])
        pool = rng.randbytes(len(sets) * 24)
        for t in range(8):
            # rotate the pool so each run sees different noise
            rot = (t * 37) % len(pool)
            p = pool[rot:] + pool[:rot] if rot else pool
            ub = min(ub, noise_greedy_run(sets, setlists, inclists,
                                          full, p, ub))
            if ub <= lb:
                return base + ub

    tables = make_tables(w, n)
    memo = {}

    # --- iterative-deepening DFS ---
    def dfs(rem, k, tables, pref=pref, conflict=conflict,
            esets=esets, memo=memo):
        if not rem:
            return True
        if k == 0:
            return False
        prev = memo.get(rem, -1)
        if prev >= k:
            return False
        pc = rem.bit_count()
        if k >= pc:
            return True
        if pc > pref[k]:
            memo[rem] = k
            return False
        ws = (tables[0][rem & 255] + tables[1][(rem >> 8) & 255] +
              tables[2][(rem >> 16) & 255] + tables[3][(rem >> 24) & 255] +
              tables[4][rem >> 32])
        if ws > k + 1e-7:
            memo[rem] = k
            return False
        e = (rem & -rem).bit_length() - 1
        if k == 1:
            for s in esets[e]:
                if not (rem & ~s):
                    return True
            memo[rem] = k
            return False
        if ws > k - 1.0:
            # greedy packing bound
            avail = rem & ~conflict[e]
            pk = 1
            while avail:
                pk += 1
                if pk > k:
                    break
                avail &= ~conflict[(avail & -avail).bit_length() - 1]
            if pk > k:
                memo[rem] = k
                return False
        keep = esets[e]
        for s in keep:
            if dfs(rem & ~s, k - 1, tables):
                return True
        if memo.get(rem, -1) < k:
            memo[rem] = k
        return False

    # root branching with depth-1 dual re-optimisation (warm start)
    e0 = (full & -full).bit_length() - 1
    root_opts = [s for _, s in sorted([(-(s & full).bit_count(), s)
                                       for s in esets[e0]])]
    keep = []
    for s in root_opts:
        if any(not ((s & ~t) & full) for t in keep):
            continue
        keep.append(s)
    branch_info = []
    do_d1 = ub - lb >= 3
    for s in keep:
        rem1 = full & ~s
        if not rem1 or not do_d1:
            branch_info.append((rem1, tables, 0.0))
            continue
        elems1 = []
        x = rem1
        while x:
            b = x & -x
            elems1.append(b.bit_length() - 1)
            x ^= b
        idx = [-1] * n
        for i, e in enumerate(elems1):
            idx[e] = i
        rsets = list({t & rem1 for t in sets if t & rem1})
        setlists1 = []
        inclists1 = [[] for _ in elems1]
        for j, t in enumerate(rsets):
            l = []
            x = t
            while x:
                b = x & -x
                e = idx[b.bit_length() - 1]
                l.append(e)
                inclists1[e].append(j)
                x ^= b
            setlists1.append(tuple(l))
        inclists1 = [tuple(l) for l in inclists1]
        w1 = dual_weights(setlists1, inclists1, len(elems1), 20,
                          w0=[w[e] for e in elems1])
        wfull = [0.0] * n
        for e, wi in zip(elems1, w1):
            wfull[e] = wi
        branch_info.append((rem1, make_tables(wfull, n), sum(w1)))
    for K in range(lb, ub):
        if K == 0:
            continue
        for rem1, tabs, wsum1 in branch_info:
            if not rem1:
                return base + K
            if wsum1 > K - 1 + 1e-7:
                continue
            if dfs(rem1, K - 1, tabs):
                return base + K
    return base + ub


def solve_data(data):
    if not data:
        return ""
    p = 0
    T = data[p]
    p += 1
    out = []
    for _ in range(T):
        U = data[p]
        M = data[p + 1]
        p += 2
        raw = []
        for _ in range(M):
            k = data[p]
            p += 1
            mm = 0
            for _ in range(k):
                mm |= 1 << data[p]
                p += 1
            if mm:
                raw.append(mm)
        out.append(str(solve_one(U, raw)))
    return "\n".join(out) + "\n"


def main():
    in_dir = "/input"
    files = []
    if os.path.isdir(in_dir):
        files = sorted(f for f in os.listdir(in_dir)
                       if os.path.isfile(os.path.join(in_dir, f)))
    if files:
        os.makedirs("/output", exist_ok=True)
        for name in files:
            with open(os.path.join(in_dir, name), "rb") as fh:
                data = list(map(int, fh.read().split()))
            stem = name[:-3] if name.endswith(".in") else name
            with open(os.path.join("/output", stem + ".out"), "w") as fh:
                fh.write(solve_data(data))
    else:
        data = list(map(int, sys.stdin.buffer.read().split()))
        sys.stdout.write(solve_data(data))


if __name__ == "__main__":
    main()
