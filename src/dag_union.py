"""Santa 2026: merge MANY candidate programs at DAG level per puzzle (v2).

Pipeline per puzzle:
 1. Parse every candidate program into value definitions (value -> [(op,a,b)]).
 2. Greedy set-cover: pick for each target a definition minimising NEW nodes added to the
    shared union; then local-search replacements that shrink the union.
 3. Emit one straight-line program with 48 registers, refcount-based freeing and LRU eviction.

Usage: python3 santa_dag_union.py out.csv cand1.csv cand2.csv ...
Env: WORKERS (default 8), ONLY (puzzle substring), DEBUG (puzzle id)
"""
import csv, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor

csv.field_size_limit(10**9)
D = os.environ.get('SANTA_DIR', 'data/')
if not D.endswith('/') and not D.endswith('\\'):
    D += '/'
sys.path.insert(0, D)
from santa_io import read_puzzles, replay

INF = 10**9


def calc(op, a, b, lim):
    if op == '+':
        v = a + b
    elif op == '-':
        v = a - b if a > b else 0
    elif op == '*':
        v = a * b
    else:
        v = a // b if (b and a % b == 0) else 0
    return v if 0 < v <= lim else 0


def parse_prog(starts, lim, prog, regs=48):
    reg = list(starts) + [None] * (regs - len(starts))
    defs = {}
    ss = set(starts)
    for ins in prog:
        op, i, j, d = ins
        a, b = reg[i], reg[j]
        if a is None or b is None:
            return None
        v = calc(op, a, b, lim)
        if v == 0:
            return None
        reg[d] = v
        if v not in ss:
            cur = defs.get(v)
            ent = (op, a, b)
            if cur is None:
                defs[v] = [ent]
            elif len(cur) < 10 and ent not in cur:
                cur.append(ent)
    return defs


def children(op, a, b):
    return (a, b)


def solve_puzzle(args):
    pid, starts, targets, lim, regs, cand_progs, best_len = args
    ss = set(starts)
    best_prog = min(cand_progs, key=lambda x: len(x[1]))[1]
    best_n = best_len

    defs = {}
    for name, prog in cand_progs:
        d = parse_prog(starts, lim, prog, regs)
        if d is None:
            continue
        for v, ds in d.items():
            cur = defs.get(v)
            if cur is None:
                defs[v] = list(ds)
            else:
                for ent in ds:
                    if ent not in cur and len(cur) < 10:
                        cur.append(ent)
    if not defs:
        return pid, best_prog, best_n, 'no_defs', 0

    cost = {v: 0 for v in ss}
    for _ in range(30):
        changed = False
        for v, ds in defs.items():
            c = INF
            for op, a, b in ds:
                ca, cb = cost.get(a, INF), cost.get(b, INF)
                if ca + cb + 1 < c:
                    c = ca + cb + 1
            if c < cost.get(v, INF):
                cost[v] = c
                changed = True
        if not changed:
            break

    need_targets = [t for t in targets if t not in ss and t in defs]
    if len(need_targets) < sum(1 for t in targets if t not in ss):
        return pid, best_prog, best_n, 'missing_target_def', 0

    def pickdef(v):
        if v in chosen:
            return chosen[v]
        if v in base_choice:
            return base_choice[v]
        ds = defs.get(v)
        if not ds:
            return None
        best = None
        for ent in ds:
            ca, cb = cost.get(ent[1], INF), cost.get(ent[2], INF)
            key = (ca + cb, ent)
            if best is None or key < best[0]:
                best = (key, ent)
        return best[1]

    def add_tree(v, into):
        stack = [v]
        seen = set()
        while stack:
            x = stack.pop()
            if x in seen or x in ss or x in into:
                continue
            seen.add(x)
            into.add(x)
            d = pickdef(x)
            if d:
                stack.append(d[1])
                stack.append(d[2])

    def tree_nodes(v, chosen_):
        seen = set()
        stack = [v]
        while stack:
            x = stack.pop()
            if x in seen or x in ss:
                continue
            seen.add(x)
            d = pickdef(x)
            if d is None:
                return None
            stack.append(d[1])
            stack.append(d[2])
        return seen

    def new_nodes(a, b, union):
        seen = set()
        cnt = 0
        stack = [a, b]
        while stack:
            x = stack.pop()
            if x in seen or x in ss or x in union:
                continue
            seen.add(x)
            ds = defs.get(x)
            if not ds:
                return INF
            cnt += 1
            d = pickdef(x)
            if d is None:
                return INF
            stack.append(d[1])
            stack.append(d[2])
        return cnt

    # ---- start from the best single program, then try to shrink it ----
    base_defs = parse_prog(starts, lim, best_prog, regs) or {}
    base_choice = {v: ds[0] for v, ds in base_defs.items()}
    chosen = {}
    for t in need_targets:
        if t in base_defs:
            chosen[t] = base_defs[t][0]
        else:
            ds = defs.get(t)
            if not ds:
                return pid, best_prog, best_n, 'base_missing_target', 0
            chosen[t] = ds[0]
    union = set()
    for t in chosen:
        add_tree(t, union)

    # ---- local search: shrink union ----
    from collections import defaultdict
    for _ in range(3):
        usage = defaultdict(int)
        tnodes = {}
        for t in chosen:
            nodes = tree_nodes(t, chosen)
            if nodes is None:
                return pid, best_prog, best_n, 'bad_tree', 0
            tnodes[t] = nodes
            for v in nodes:
                usage[v] += 1
        improved = 0
        for t in list(chosen.keys()):
            old = tnodes[t]
            old_only = {v for v in old if usage.get(v, 0) <= 1}
            best_alt, best_delta = None, 0
            for ent in defs[t]:
                op, a, b = ent
                # nodes needed if this tree replaces old
                freed = old_only
                remain = union - freed
                cnt = new_nodes(a, b, remain)
                delta = cnt - len(freed)
                if delta < best_delta:
                    best_delta, best_alt = delta, ent
            if best_alt is not None:
                chosen[t] = best_alt
                improved += 1
        if not improved:
            break

    # rebuild union as the exact closure of the chosen target definitions
    union = set()
    for t in chosen:
        add_tree(t, union)

    # ---- emit ----
    # consumer refcounts: each parent edge + each target counts one
    refs = {}
    for t in chosen:
        refs[t] = refs.get(t, 0) + 1
    for t in chosen:
        stack = [t]
        seen = set()
        while stack:
            v = stack.pop()
            if v in seen or v in ss:
                continue
            seen.add(v)
            d = pickdef(v)
            if d is None:
                return pid, best_prog, best_n, 'bad_pick', 0
            for x in (d[1], d[2]):
                refs[x] = refs.get(x, 0) + 1
                stack.append(x)

    # last target index that still needs a value (rough next-use)
    lastuse = {}
    for ti, t in enumerate(chosen):
        st = [t]
        seen = set()
        while st:
            v = st.pop()
            if v in seen or v in ss:
                continue
            seen.add(v)
            lastuse[v] = ti
            d = pickdef(v)
            if d:
                st.append(d[1])
                st.append(d[2])

    regarr = list(starts) + [None] * (regs - len(starts))
    rmap = {v: i for i, v in enumerate(starts)}
    pinned = set(range(len(starts)))
    prog = []
    protect = set()
    cur_target = [0]

    def free_reg():
        for i in range(regs):
            if regarr[i] is None and i not in pinned:
                return i
        bestv, bestf = None, -2
        for v, r in rmap.items():
            if r in pinned or v in protect or refs.get(v, 0) > 0:
                continue
            f = lastuse.get(v, -1)
            if f > bestf:
                bestf, bestv = f, v
        if bestv is not None:
            r = rmap.pop(bestv)
            regarr[r] = None
            return r
        # nothing free: evict value with farthest next use, may be recomputed later
        bestv, bestf = None, -3
        for v, r in rmap.items():
            if r in pinned or v in protect:
                continue
            f = lastuse.get(v, -1)
            if f > bestf:
                bestf, bestv = f, v
        if bestv is None:
            return None
        r = rmap.pop(bestv)
        regarr[r] = None
        return r

    sys.setrecursionlimit(10000)

    def emit(v):
        if v in ss:
            return rmap.get(v)
        if v in rmap:
            return rmap[v]
        d = pickdef(v)
        if d is None:
            if os.environ.get('DEBUG') == pid:
                print('DEBUG_NODEF', v, 'in_defs', v in defs, 'start', v in ss, flush=True)
            return None
        op, a, b = d
        ra = emit(a)
        if ra is None:
            return None
        protect.add(a)
        rb = emit(b)
        if rb is None:
            protect.discard(a)
            return None
        protect.add(b)
        r = free_reg()
        if r is None:
            if os.environ.get('DEBUG') == pid:
                print('DEBUG_NOREG live', len(rmap), 'prog', len(prog), flush=True)
            protect.discard(a)
            protect.discard(b)
            return None
        regarr[r] = v
        rmap[v] = r
        prog.append([op, ra, rb, r])
        protect.discard(a)
        protect.discard(b)
        for x in (a, b):
            refs[x] = max(0, refs.get(x, 0) - 1)
        return r

    for t in sorted(chosen.keys(), key=lambda x: (cost.get(x, INF), -len(tree_nodes(x, chosen) or ()))):
        if emit(t) is None:
            return pid, best_prog, best_n, 'emit_fail', 0

    ok, msg = replay(starts, targets, lim, prog, regs)
    if (not ok or len(prog) > 4096) and os.environ.get('DEBUG') == pid:
        print('DEBUG_INVALID', msg, 'len', len(prog), flush=True)
        try:
            idx = int(msg.split('@')[1])
            rr = list(starts) + [None] * (regs - len(starts))
            for k, ins in enumerate(prog[:idx + 1]):
                op, i, j, d = ins
                if k >= idx - 3:
                    print(' step', k, ins, 'a', rr[i] if i < len(rr) else '?', 'b', rr[j] if j < len(rr) else '?', flush=True)
                a, b = rr[i], rr[j]
                v = calc(op, a, b, lim)
                rr[d] = v
        except Exception as e:
            print('debug fail', e, flush=True)
    if not ok or len(prog) > 4096:
        return pid, best_prog, best_n, 'invalid:' + msg, len(union)
    if os.environ.get('DEBUG') == pid:
        print('DEBUG', pid, 'union', len(union), 'emit', len(prog), 'best', best_n, flush=True)
    n = len(prog)
    if n < best_n:
        return pid, prog, n, 'win', len(union)
    return pid, best_prog, best_n, 'lose', len(union)


def main():
    out = sys.argv[1]
    cands = sys.argv[2:]
    puzzles = list(read_puzzles(D + 'puzzles.csv'))
    bypid = {}
    for path in cands:
        with open(path, encoding='utf-8') as f:
            for r in csv.DictReader(f):
                bypid.setdefault(r['id'], []).append((os.path.basename(path), json.loads(r['program'])))
    only = os.environ.get('ONLY', '')
    if only:
        puzzles = [p for p in puzzles if only in p[0]]

    tasks = []
    for pid, s, t, lim, reg in puzzles:
        progs = bypid.get(pid, [])
        if not progs:
            continue
        bl = min(len(p) for _, p in progs)
        tasks.append((pid, s, t, lim, reg, progs, bl))

    WORKERS = int(os.environ.get('WORKERS', '8'))
    t0 = time.time()
    res = {}
    wins = 0
    with ProcessPoolExecutor(WORKERS) as pool:
        for k, (pid, prog, n, status, usz) in enumerate(pool.map(solve_puzzle, tasks, chunksize=4)):
            res[pid] = (prog, n)
            if status == 'win':
                wins += 1
            if (k + 1) % 100 == 0:
                print('done %d/%d elapsed %.0fs wins %d' % (k + 1, len(tasks), time.time() - t0, wins), flush=True)
    total = sum(n for _, n in res.values())
    print('DAGUNION SCORE', total, 'puzzles', len(res), 'wins', wins, flush=True)
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['id', 'program'])
        for pid, s, t, lim, reg in puzzles:
            if pid in res:
                w.writerow([pid, json.dumps(res[pid][0], separators=(',', ':'))])


if __name__ == '__main__':
    main()
