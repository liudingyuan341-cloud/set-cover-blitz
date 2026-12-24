import sys
sys.setrecursionlimit(10000)

def solve_one(U, raw):
    full = (1 << U) - 1
    uni = 0
    for s in raw:
        uni |= s
    if uni != full:
        return -1
    # dedupe, drop dominated sets
    uniq = list(set(raw))
    uniq.sort(key=lambda s: -s.bit_count())
    keep = []
    for a in uniq:
        dominated = False
        for b in keep:
            if not (a & ~b):
                dominated = True
                break
        if not dominated:
            keep.append(a)
    # essential-set reduction, iterated
    base = 0
    covered0 = 0
    sets = keep
    while True:
        rem = full & ~covered0
        if not rem:
            return base
        cnt = {}
        last = {}
        for s in sets:
            g = s & rem
            x = g
            while x:
                b = x & -x
                e = b.bit_length() - 1
                cnt[e] = cnt.get(e, 0) + 1
                last[e] = s
                x ^= b
        forced = None
        x = rem
        while x:
            b = x & -x
            e = b.bit_length() - 1
            if cnt.get(e, 0) == 1:
                forced = last[e]
                break
            x ^= b
        if forced is None:
            break
        base += 1
        covered0 |= forced
        sets = [s for s in sets if s & ~covered0]
        # drop sets dominated on remaining elements
        sets.sort(key=lambda s: -(s & ~covered0).bit_count())
        nk = []
        for a in sets:
            ar = a & ~covered0
            if any(not (ar & ~(b & ~covered0)) for b in nk):
                continue
            nk.append(a)
        sets = nk
    rem0 = full & ~covered0
    # greedy upper bound (best of a few deterministic variants)
    def greedy(order):
        cov = covered0
        n = base
        pool = list(order)
        while cov != full:
            bs = 0; bg = 0
            for s in pool:
                g = (s & ~cov).bit_count()
                if g > bs:
                    bs = g; bg = s
            cov |= bg; n += 1
        return n
    best = greedy(sets)
    if best == base + 1:
        return best
    # element -> sets (restricted to remaining universe)
    esets = [[] for _ in range(U)]
    for s in sets:
        x = s & rem0
        while x:
            b = x & -x
            esets[b.bit_length() - 1].append(s)
            x ^= b
    # conflict mask per element: elements sharing some set with it
    conflict = [0] * U
    for e in range(U):
        m = 0
        for s in esets[e]:
            m |= s
        conflict[e] = m & rem0
    maxgain0 = max((s & rem0).bit_count() for s in sets)
    memo = {}

    def packing_lb(rem):
        lb = 0
        avail = rem
        while avail:
            # pick element whose conflict removes fewest from avail
            best_e = -1; best_rm = 10 ** 9
            x = avail
            while x:
                b = x & -x
                e = b.bit_length() - 1
                rm = (conflict[e] & avail).bit_count()
                if rm < best_rm:
                    best_rm = rm; best_e = e
                    if rm <= 1:
                        break
                x ^= b
            lb += 1
            avail &= ~conflict[best_e]
        return lb

    def dfs(rem, depth):
        nonlocal best
        if not rem:
            if depth < best:
                best = depth
            return
        # memo
        prev = memo.get(rem)
        if prev is not None and prev <= depth:
            return
        memo[rem] = depth
        # lower bounds
        lb = packing_lb(rem)
        size_lb = (rem.bit_count() + maxgain0 - 1) // maxgain0
        if size_lb > lb:
            lb = size_lb
        if depth + lb >= best:
            return
        # branch element: fewest covering sets (count sets hitting rem)
        best_opts = None
        x = rem
        while x:
            b = x & -x
            e = b.bit_length() - 1
            # Since e is uncovered, every precomputed set containing it is an option.
            opts = esets[e]
            if best_opts is None or len(opts) < len(best_opts):
                best_opts = opts
                if len(opts) <= 2:
                    break
            x ^= b
        branch_opts = sorted(best_opts, key=lambda s: -(s & rem).bit_count())
        for s in branch_opts:
            dfs(rem & ~s, depth + 1)
            if depth + lb >= best:
                return

    dfs(rem0, base)
    return best

def main():
    import os
    raw_in = None
    out_path = None
    try:
        names = os.listdir("/input")
        ins = [n for n in names if n.endswith(".in")]
        if ins:
            name = ins[0]
            with open(os.path.join("/input", name), "rb") as f:
                raw_in = f.read()
            out_path = os.path.join("/output", name[:-3] + ".out")
    except OSError:
        raw_in = None
    if raw_in is None:
        raw_in = sys.stdin.buffer.read()
    data = list(map(int, raw_in.split()))
    if not data:
        return
    p = 0
    T = data[p]; p += 1
    out = []
    for _ in range(T):
        U = data[p]; M = data[p + 1]; p += 2
        raw = []
        for _ in range(M):
            k = data[p]; p += 1
            m = 0
            for _ in range(k):
                m |= 1 << data[p]; p += 1
            if m:
                raw.append(m)
        out.append(str(solve_one(U, raw)) if U else "0")
    text = "\n".join(out) + "\n"
    if out_path:
        import os
        os.makedirs("/output", exist_ok=True)
        with open(out_path, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)

if __name__ == "__main__":
    main()
