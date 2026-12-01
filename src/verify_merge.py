"""Merge Santa submissions per puzzle: keep the shortest VALID program. Usage:
python santa_merge_1118.py in1.csv in2.csv ... out.csv"""
import csv, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from santa_io import read_puzzles, replay

csv.field_size_limit(10**9)
D = os.environ.get('SANTA_DIR', 'data/')
puzzles = {pid: (s, t, lim, reg) for pid, s, t, lim, reg in read_puzzles(D + 'puzzles.csv')}
best = {}
for path in sys.argv[1:-1]:
    name = os.path.basename(path)
    tot = win = bad = 0
    with open(path, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            pid = r['id']
            prog = json.loads(r['program'])
            s, t, lim, reg = puzzles[pid]
            ok, msg = replay(s, t, lim, prog, reg)
            if not ok:
                bad += 1
                continue
            tot += len(prog)
            if pid not in best or len(prog) < len(best[pid]):
                best[pid] = prog
                win += 1
    print(name, 'total', tot, 'wins', win, 'bad', bad, flush=True)
out = sys.argv[-1]
total = sum(len(p) for p in best.values())
with open(out, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['id', 'program'])
    for pid in puzzles:
        if pid in best:
            w.writerow([pid, json.dumps(best[pid], separators=(',', ':'))])
mx = max(len(json.dumps(p, separators=(',', ':')).encode()) for p in best.values())
print('MERGED SCORE', total, 'covered', len(best), 'max_cell', mx, flush=True)
