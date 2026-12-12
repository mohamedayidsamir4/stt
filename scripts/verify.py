import json,glob,collections,io,soundfile as sf,hashlib
from pathlib import Path
for k,pat in [('8k','stt_'),('24k','stt24')]:
 meta={r['clip']:r for f in glob.glob('datasets/raw/'+k+'/manifest*jsonl') for r in map(json.loads,open(f))}
 records=collections.defaultdict(list)
 errors=collections.Counter()
 for f in glob.glob('datasets/processed/'+pat+'*jsonl'):
  for n,d,flags,h,*p in map(json.loads,open(f)):
   records[n].append((d,h,flags,Path(f).stem))
   errors.update(flags[:1])
 valid={n:v[0] for n,v in records.items() if n in meta and all(t[0] for t in v) and len({t[1] for t in v})==1}
 missing=meta.keys()-records.keys()
 print(k,len(records),sum(map(len,records.values())),len(valid),sum(v[0] for v in valid.values())/3600,errors)
 print('missing',len(missing),collections.Counter(n.split('/')[1] for n in missing),'orphans',len(records.keys()-meta.keys()),'invalid present',len(meta)-len(valid)-len(missing))
 print('duplicates',sum(len(v)>1 for v in records.values()),'unique pcm',len(set(v[1] for v in valid.values())))
 print('missing examples',sorted(missing)[:3])
 print('unmatched',collections.Counter(v[0][3] for n,v in records.items() if n not in meta).most_common(6))
 json.dump({n:v[0] for n,v in valid.items()},open('datasets/manifests/'+k+'.json','w'))
 json.dump(dict(missing=sorted(missing),orphans=sorted(records.keys()-meta.keys()),duplicate=[n for n,v in records.items() if len(v)>1],invalid=sorted((meta.keys()&records.keys())-valid.keys())),open('reports/'+k+'-exceptions.json','w'))
