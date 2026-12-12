import json,jiwer,numpy as np,re,collections,glob
def norm(x):
 return ' '.join(re.sub(r'[^\w\s]',' ',re.sub('[ً-ْـ]','',x.lower())).translate(str.maketrans('إأآى','اااي')).split())
def pct(a):
 return np.round(np.percentile(a,[50,95,99])*1000,1).tolist() if a else None
def numbers(x):
 words=dict(zip('صفر واحد اتنين تلاته تلاتة اربعه اربعة خمسه خمسة سته ستة سبعه سبعة تمانيه تمانية تسعه تسعة عشرة عشره'.split(),'0 1 2 3 3 4 4 5 5 6 6 7 7 8 8 9 9 10 10'.split()))
 return ''.join(w if w.isdecimal() else words.get(w,'') for w in norm(x).split())
def latin(x):return re.findall('[a-z]+',x.lower())
for mode in ['offline','streaming']:
 path='evaluations/baseline/'+mode+'/'
 groups=collections.defaultdict(dict)
 for r in map(json.loads,open(path+'raw.jsonl')):
  key='/'.join(map(str,[r['hz'],r['codec'],r['chunk'],r['frame'],r['lang'] or 'auto',r['n'],r['id'] if r['id'] in ['natural','interrupt'] else 'stress' if r['stress'] else 'clean']))
  groups[key].setdefault(r['id'] if r['n']==1 else len(groups[key]),r)
 out={}
 for k,g in groups.items():
  a=[r for r in g.values() if r['ref']]
  if not a:continue
  t=[r for r in g.values() if not r['ref']]
  d=out[k]={'clips':len(a),'silence':[sum(bool(r['hyp']) for r in t),len(t)]}
  for label,fn in [('strict',str),('normalized',norm)]:
   x,y=([fn(r[h]) for r in a] for h in ('ref','hyp'))
   m=jiwer.process_words(x,y)
   d[label]=[m.wer,jiwer.cer(x,y),m.substitutions,m.deletions,m.insertions]
  for name,fn,test in [('latin',latin,lambda r:latin(r['ref'])),('number',numbers,lambda r:'الرقم سبعة' in r['ref']),('phone',numbers,lambda r:r['ref'].startswith(('رقمي','صفر عشرة')))]:
   b=[r for r in a if test(r)]
   d[name]=[sum(fn(r['ref'])==fn(r['hyp']) for r in b),len(b)]
   if name=='latin' and b:d['switchWER']=jiwer.wer([norm(r['ref']) for r in b],[norm(r['hyp']) for r in b])
  for h in ('partial','stable','final','late','resample','compute'):
   v=[r[h] for r in a if r[h]!=None]
   d[h]=pct(v);d[h+'Count']=len(v)
  d['rtf']=sum(r['compute'] for r in a)/sum(r['seconds'] for r in a)
  d['gpuMiB']=max(r['gpuMiB'] for r in a)
  d['maxFinal']=max(r['final'] for r in a)
  d['throughput']=sum(r['seconds'] for r in a)/(max(r['final']+(r['seconds'] if r['chunk'] else 0) for r in a) if a[0]['n']>1 else sum(r['final']+(r['seconds'] if r['chunk'] else 0) for r in a))
  d['revision']=[sum(not y.startswith(x) for r in a for (_,x),(_,y) in zip(r['events'],r['events'][1:])),sum(max(0,len(r['events'])-1) for r in a)]
 json.dump(out,open(path+'scores.json','w'),indent=2)
 with open('reports/baseline_'+mode+'.md','w') as f:
  print('# Original QwenCleo pilot\n\nRate/codec/chunk seconds/frame ms/language/sessions/condition. Speech only. Latency in ms, P50/P95/P99. See scores.json for counts, strict scores, silence and category results.\n\n|Configuration|N|Normalized WER|CER|First partial|Stable first word|Final|Compute RTF|GPU MiB|\n|---|---|---|---|---|---|---|---|---|',file=f)
  for k,d in out.items():print('|',k,'|',d['clips'],'| %.2f%% | %.2f%% |'%tuple(100*x for x in d['normalized'][:2]),d['partial'],'|',d['stable'],'|',d['final'],'| %.3f | %.0f |'%(d['rtf'],d['gpuMiB']),file=f)
