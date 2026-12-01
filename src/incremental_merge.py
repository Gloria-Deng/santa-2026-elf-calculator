"""Incremental merge: only replay programs strictly shorter than incumbent. CPU-fast incremental verifier.
Usage: python r8b_inc_1127.py incumbent.csv new1.csv ... new9.csv out.csv"""
import csv, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from santa_io import read_puzzles, replay

csv.field_size_limit(10**9)
D = os.environ.get('SANTA_DIR', 'data/')
puzzles = {pid: (s, t, lim, reg) for pid, s, t, lim, reg in read_puzzles(D + 'puzzles.csv')}

inc_path = sys.argv[1]
out_path = sys.argv[-1]
best = {}
for r in csv.DictReader(open(inc_path, encoding='utf-8')):
    best[r['id']] = json.loads(r['program'])
print('incumbent total', sum(len(p) for p in best.values()), 'n', len(best), flush=True)

for path in sys.argv[2:-1]:
    name = os.path.basename(os.path.dirname(path)) or os.path.basename(path)
    wins = bad = checked = 0
    for r in csv.DictReader(open(path, encoding='utf-8')):
        pid = r['id']
        if pid not in puzzles or pid not in best:
            continue
        prog = json.loads(r['program'])
        if len(prog) >= len(best[pid]):
            continue
        checked += 1
        s, t, lim, reg = puzzles[pid]
        ok, msg = replay(s, t, lim, prog, reg)
        if not ok:
            bad += 1
            continue
        best[pid] = prog
        wins += 1
    print(name, 'checked', checked, 'wins', wins, 'bad', bad, flush=True)

total = sum(len(p) for p in best.values())
with open(out_path, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['id', 'program'])
    for pid in puzzles:
        if pid in best:
            w.writerow([pid, json.dumps(best[pid], separators=(',', ':'))])
mx = max(len(json.dumps(p, separators=(',', ':')).encode()) for p in best.values())
print('MERGED SCORE', total, 'covered', len(best), 'max_cell', mx, flush=True)
