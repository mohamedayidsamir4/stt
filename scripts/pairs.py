from pathlib import Path
import json,csv,hashlib,collections,re
root=Path('datasets/raw')
def key(r):return r['clip'].rsplit('.',1)[0]
bad={key(r) for r in csv.DictReader(open(root/'24k/EXCLUDE_FROM_TRAINING.csv'))}
def read(k):
 a=[json.loads(l) for f in sorted((root/k).glob('manifest*jsonl')) for l in open(f)]
 d={key(r):r for r in a}
 print(k,len(a),len(d),len(set(r['dialogue_id'] for r in a)),len(set((r['producer'],r['dialogue_id']) for r in a)),len(set(r['source'] for r in a)),sum(r['duration_s'] for r in a)/3600,len(bad&d.keys()))
 return d
a,b=map(read,['8k','24k'])
print('only',len(a.keys()-b.keys()),len(b.keys()-a.keys()))
fields='producer dialogue_id turn_index speaker source start end text'.split()
diff={k for k in a.keys()&b.keys() if any(a[k][f]!=b[k][f] for f in fields)}
print('conflicts',len(diff))
s=collections.Counter()
files={n:open('datasets/splits/'+n+'.jsonl','w') for n in ('train','validation','test','excluded')}
for k,r in a.items():
 h=int(hashlib.sha256(r['dialogue_id'].encode()).hexdigest(),16)%40
 n='excluded' if k in bad|diff or not r['text'].strip() else ('test' if h==0 else 'validation' if h==1 else 'train')
 s[n]+=1
 print(json.dumps(dict(id=k,paired=k in b,**r),ensure_ascii=False),file=files[n])
print(s)
json.dump(s,open('reports/split_statistics.json','w'))
