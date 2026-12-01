"""Score Santa submission CSVs : total instruction count per file."""
import csv, json, sys, os
D = os.environ.get('SANTA_DIR', 'data/')
for p in sys.argv[1:]:
    path = p if os.path.isabs(p) else D + p
    rows = list(csv.DictReader(open(path)))
    tot = sum(len(json.loads(r['program'])) for r in rows)
    mx = max(len(r['program'].encode()) for r in rows)
    print(p, 'SCORE', tot, 'n', len(rows), 'max_cell', mx, flush=True)
