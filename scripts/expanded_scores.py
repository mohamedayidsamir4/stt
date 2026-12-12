import glob,json,numpy as np,re,jiwer
from pathlib import Path
out={}
def norm(x):return ' '.join(re.sub(r'[^\w\s]',' ',re.sub('[ً-ْـ]','',x.lower())).translate(str.maketrans('إأآى','اااي')).split())
def pct(x):return np.round(1000*np.percentile(x,[50,95,99]),1).tolist() if x else []
for f in glob.glob('evaluations/expanded/*jsonl'):
 a=list(map(json.loads,open(f)))
 if not a:continue
 p=[];s=[]
 for r in a:
  ev=r['events'];h=r['hyp'].split()[:1]
  if ev and ev[0][0]<r['seconds']:p.append(ev[0][0])
  for i,(t,v) in enumerate(ev):
   if t<r['seconds'] and h and all(u.split()[:1]==h for _,u in ev[i:]):s.append(t);break
 x,y=([norm(r[n]) for r in a] for n in ('ref','hyp'))
 out[Path(f).stem]=dict(n=len(a),wer=jiwer.wer(x,y),cer=jiwer.cer(x,y),partial=pct(p),stable=pct(s),partial_count=len(p),stable_count=len(s),final=pct([r['final'] for r in a]))
print(json.dumps(out))
json.dump(out,open('reports/expanded.json','w'),indent=2)
