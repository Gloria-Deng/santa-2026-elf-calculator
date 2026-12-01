"""Peephole DAG rewrite + cost-aware register allocation.
Usage: python santa_peephole_1118.py <in_submission.csv> <out_submission.csv>
Env: WORKERS (default 8), REPS (default 400), ROUNDS (default 30)."""
import csv, json, os, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

csv.field_size_limit(10**9)
D = os.environ.get('SANTA_DIR', 'data/')
sys.path.insert(0, D)
from santa_io import read_puzzles, replay

WORKERS = int(os.environ.get('WORKERS', '8'))
REPS = int(os.environ.get('REPS', '400'))
ROUNDS = int(os.environ.get('ROUNDS', '30'))
ALLOC = os.environ.get('SANTA_ALLOC', 'bin/alloc_reg')

puzzles = {pid: {'starts': s, 'targets': sorted(t), 'limit': lim, 'registers': reg}
           for pid, s, t, lim, reg in read_puzzles(D + 'puzzles.csv')}


def calc(op, a, b, lim):
    if op == '+': v = a + b
    elif op == '-': v = a - b if a > b else 0
    elif op == '*': v = a * b
    else: v = a // b if b and a % b == 0 else 0
    return v if 0 < v <= lim else 0


def to_graph(p, cell):
    reg = list(p['starts']) + [None] * 48
    starts = set(p['starts'])
    defs = {}
    for op, i, j, d in json.loads(cell):
        a, b = reg[i], reg[j]
        v = calc(op, a, b, p['limit'])
        reg[d] = v
        if v not in defs and v not in starts:
            defs[v] = (op, a, b)
    return defs


def needed(p, defs):
    starts = set(p['starts'])
    need, stack = set(), [t for t in p['targets'] if t not in starts]
    while stack:
        v = stack.pop()
        if v in need or v in starts: continue
        need.add(v)
        _, a, b = defs[v]
        stack += (a, b)
    return need


def ancestors(defs, starts):
    memo = {}
    def f(v):
        if v in starts:
            return frozenset()
        if v in memo:
            return memo[v]
        stack = [(v, False)]
        while stack:
            x, done = stack.pop()
            if x in starts or x in memo:
                continue
            _, a, b = defs[x]
            if done:
                memo[x] = frozenset((a, b)) | memo.get(a, frozenset()) | memo.get(b, frozenset())
            else:
                stack.append((x, True))
                if b not in starts and b not in memo:
                    stack.append((b, False))
                if a not in starts and a not in memo:
                    stack.append((a, False))
        return memo.get(v, frozenset())
    return f


def peephole(p, defs, max_rounds=ROUNDS):
    starts, lim = set(p['starts']), p['limit']
    defs = {v: defs[v] for v in needed(p, defs)}
    improved, rounds = True, 0
    while improved and rounds < max_rounds:
        improved, rounds = False, rounds + 1
        nodes = list(defs) + list(starts)
        nodeset = set(nodes)
        dep = ancestors(defs, starts)
        size = len(defs)
        pairs = {}
        for i, a in enumerate(nodes):
            for b in nodes[:i + 1]:
                for op, x, y in (('+', a, b), ('-', max(a, b), min(a, b)), ('*', a, b), ('/', max(a, b), min(a, b))):
                    r = calc(op, x, y, lim)
                    if r and r not in pairs: pairs[r] = (op, x, y)
        for v in sorted(defs, key=lambda x: -x):
            if v not in defs: continue
            best_gain, best = 0, None
            tried = 0
            for c in nodes:
                if c == v or c not in nodeset: continue
                for w, op2, w_first in ((v - c, '+', True), (c - v, '-', False), (v + c, '-', True),
                                        (v // c if v % c == 0 else 0, '*', True),
                                        (v * c if v * c <= lim else 0, '/', True)):
                    if w <= 0 or w in nodeset or w not in pairs: continue
                    o1, a1, b1 = pairs[w]
                    if v in (a1, b1) or a1 not in nodeset or b1 not in nodeset: continue
                    if v in dep(a1) or v in dep(b1) or v in dep(c): continue
                    trial = dict(defs)
                    trial[w] = (o1, a1, b1)
                    trial[v] = (op2, w, c) if w_first else (op2, c, w)
                    gain = size - len(needed(p, trial))
                    if gain > best_gain: best_gain, best = gain, (trial[v], (w, (o1, a1, b1)))
                    tried += 1
                    if tried > 200: break
                if tried > 200: break
            cands = []
            for a in nodes:
                if a == v or a not in nodeset: continue
                if v - a > 0 and v - a in nodeset and v - a != v: cands.append(('+', a, v - a))
                if a - v > 0 and a - v in nodeset: cands.append(('-', a, a - v))
                if v + a in nodeset: cands.append(('-', v + a, a))
                if v % a == 0 and v // a in nodeset and v // a != v: cands.append(('*', a, v // a))
                if v * a <= lim and v * a in nodeset and v * a != v: cands.append(('/', v * a, a))
            for c in cands:
                if (c[1], c[2]) == (defs[v][1], defs[v][2]): continue
                if v in dep(c[1]) or v in dep(c[2]): continue
                trial = dict(defs)
                trial[v] = c
                gain = size - len(needed(p, trial))
                if gain > best_gain: best_gain, best = gain, (c, None)
            if best:
                if best[1]: defs[best[1][0]] = best[1][1]
                defs[v] = best[0]
                defs = {k: defs[k] for k in needed(p, defs)}
                size, improved = len(defs), True
                dep = ancestors(defs, starts)
                nodes = list(defs) + list(starts)
                nodeset = set(nodes)
    return defs


def plan_line(pid, p, defs):
    starts, order, seen = set(p['starts']), [], set()
    for t in p['targets']:
        stack = [(t, 0)]
        while stack:
            x, done = stack.pop()
            if x in starts or x in seen: continue
            if not done:
                _, a, b = defs[x]
                stack += [(x, 1), (b, 0), (a, 0)]
            else:
                seen.add(x); order.append(x)
    toks = [pid, p['limit'], len(p['starts']), len(p['targets']), *p['starts'], *p['targets'], len(order)]
    for v in order:
        toks += [v, *defs[v]]
    return ' '.join(map(str, toks))


ORIGINAL = {}


def process(pid):
    p = puzzles[pid]
    graph = to_graph(p, ORIGINAL[pid])
    raw = len(needed(p, graph))
    opt = peephole(p, graph)
    return pid, raw, len(opt), plan_line(pid, p, opt)


def main():
    inp, outp = sys.argv[1], sys.argv[2]
    with open(inp, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            ORIGINAL[r['id']] = r['program']
    ids = sorted(puzzles)
    t0 = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        results = list(pool.map(process, ids, chunksize=8))
    plans = {pid: line for pid, _, _, line in results}
    print('graph', sum(r[1] for r in results), 'peephole', sum(r[2] for r in results),
          '%.0fs' % (time.time() - t0), flush=True)
    batches = [ids[k::WORKERS] for k in range(WORKERS)]

    def allocate(batch):
        res = subprocess.run([ALLOC, str(REPS)], input='\n'.join(plans[pid] for pid in batch),
                             text=True, capture_output=True, check=True)
        return [line.split(' ', 1) for line in res.stdout.splitlines()]

    rebuilt = {}
    with ThreadPoolExecutor(WORKERS) as pool:
        for rows in pool.map(allocate, batches):
            for pid, cell in rows:
                p = puzzles[pid]
                ok, _ = replay(p['starts'], p['targets'], p['limit'], json.loads(cell), p['registers'])
                if ok:
                    rebuilt[pid] = cell
    print('rebuilt', len(rebuilt), '%.0fs' % (time.time() - t0), flush=True)
    best = {}
    for pid in ids:
        orig_cell = ORIGINAL[pid]
        orig_n = len(json.loads(orig_cell))
        cand = orig_cell
        if pid in rebuilt and len(json.loads(rebuilt[pid])) < orig_n:
            cand = rebuilt[pid]
        best[pid] = cand
    with open(outp, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['id', 'program'])
        for pid in ids:
            w.writerow([pid, best[pid]])
    tot = sum(len(json.loads(c)) for c in best.values())
    print('PEEPHOLE_OUT SCORE', tot, 'n', len(best), flush=True)


if __name__ == '__main__':
    main()
