import json
from pathlib import Path
out=Path('evaluations/expanded')
pairs=json.load(open(out/'pairs.json'))
ids={r['id'] for r in pairs}
assert len(ids)==100
for name in ['8000-pcm-0','24000-pcm-0','8000-pcm-0.5','24000-pcm-0.5','8000-alaw-0.5','8000-ulaw-0.5']:
 rows=list(map(json.loads,open(out/(name+'.jsonl'))))
 assert len(rows)==len(ids) and {r['id'] for r in rows}==ids
 assert all('hyp' in r and r['seconds']>0 for r in rows)
print('Verified 600 results on 100 identical paired IDs')
