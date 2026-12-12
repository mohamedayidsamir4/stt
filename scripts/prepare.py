import json,re,hashlib,collections,random
from pathlib import Path
idx=json.load(open('datasets/manifests/offsets.json'))
corr=dict(map(json.loads,open('reports/correlation.jsonl')))
assert len(corr)==134256
root=Path('training/data');root.mkdir(exist_ok=True)
seen=set();sources={};stats={}
def groups(r):
 return {re.sub(r'\s*\(\d+\)$','',v.casefold().strip()) for v in [r['dialogue_id'],Path(r['source']).stem]}
for split in ['excluded','test','validation','train']:
 c=collections.Counter();rows=[]
 with open(root/(split+'-rejects.jsonl'),'w') as rejects:
  for r in map(json.loads,open('datasets/splits/'+split+'.jsonl')):
   k=r['id'];files=[idx[k+e] for e in ['.wav','.flac'] if k+e in idx]
   hashes={f[3] for f in files}
   reason=None
   if split=='excluded':reason='speaker'
   elif not files:reason='missing'
   elif any(g in sources and sources[g]!=split for g in groups(r)):reason='source_overlap'
   elif seen&hashes:reason='duplicate_pcm'
   elif any(f[4] for f in files):reason='audio_flag'
   elif corr.get(k,1)<.85:reason='energy_disagreement'
   elif not .5<=r['duration_s']<=18:reason='duration'
   elif re.search(r'[<>\[\]{}]|\ufffd',r['text']) or not any(t.isalnum() for t in r['text']):reason='annotation'
   seen.update(hashes)
   for g in groups(r):sources.setdefault(g,split)
   if reason:
    print(json.dumps([k,reason]),file=rejects);c[reason]+=1;continue
   opts=[f[:3] for f in files]
   if len(opts)==2 and int(hashlib.sha256(k.encode()).hexdigest(),16)%2:opts.reverse()
   if split!='train':opts.sort(key=lambda f:'24_' in f[0])
   rows.append([k,opts,r['text'],r['duration_s']])
   c['accepted']+=1;c['hours']+=r['duration_s']/3600;c['paired']+=int(len(opts)==2)
 random.Random(231).shuffle(rows)
 with open(root/(split+'.jsonl'),'w') as f:
  for row in rows:print(json.dumps(row,ensure_ascii=False),file=f)
 stats[split]=c;print(split,c)
json.dump(stats,open('reports/filtered.json','w'),indent=2)
