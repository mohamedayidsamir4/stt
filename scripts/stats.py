import json,collections,glob,csv
a,b=[{n.rsplit('.',1)[0]:v for n,v in json.load(open('datasets/manifests/'+k+'.json')).items()} for k in ('8k','24k')]
x={r['id'] for r in map(json.loads,open('datasets/splits/excluded.jsonl'))}
print('excluded',len(x&a.keys()),len(x&b.keys()))
for keys in (a.keys()&b.keys(),a.keys()-b.keys(),b.keys()-a.keys(),a.keys()|b.keys(),(a.keys()|b.keys())-x,a.keys()-x,b.keys()-x,(a.keys()&b.keys())-x):
 print(len(keys),len(set(k.rsplit('/',1)[0] for k in keys)),sum((b.get(k) or a[k]) for k in keys)/3600)
for k in ('8k','24k'):
 r=[r for f in glob.glob('datasets/raw/'+k+'/manifest*jsonl') for r in map(json.loads,open(f))]
 d=collections.defaultdict(set)
 for t in r:d[t['producer'],t['dialogue_id']].add(t['source'])
 print([v for v in d.values() if len(v)>1][:10])
stats={}
for f in glob.glob('datasets/splits/*.jsonl'):
 c=collections.Counter()
 for r in map(json.loads,open(f)):
  k=r['id']
  if k in a or k in b:
   c['available']+=1;c['paired']+=int(k in a and k in b);c['hours']+=(b.get(k) or a[k])/3600
 stats[f]=c
print(stats)
json.dump(stats,open('reports/available.json','w'))
