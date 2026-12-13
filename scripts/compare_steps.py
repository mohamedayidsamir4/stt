import json,re,jiwer,numpy as np
from pathlib import Path
from rapidfuzz.distance import Levenshtein
from collections import defaultdict
def norm(x):return ' '.join(re.sub(r'[^\w\s]',' ',re.sub('[ً-ْـ]','',x.lower())).translate(str.maketrans('إأآى','اااي')).split())
num={word:str(i) for i,words in enumerate(['صفر زيرو','واحد','اتنين اثنين','تلاته تلاتة ثلاثة','اربعه اربعة','خمسه خمسة','سته ستة','سبعه سبعة','تمانيه تمانية','تسعه تسعة','عشرة عشره','حداشر احداشر','اتناشر']) for word in words.split()}
def digits(t):
 return ''.join(num.get(w,w if w.isdecimal() else '') for w in norm(t).split())
def latin(t):return re.findall('[a-z]+',t.lower())
def by_id(f):return {d['id']:d for d in map(json.loads,open(f))}
def errors(x,y):
 m=jiwer.process_words(x,y)
 return dict(wer=m.wer,cer=jiwer.cer(x,y),S=m.substitutions,D=m.deletions,I=m.insertions)
def exact(a,keys,fn):
 return [sum(fn(a[k]['ref'])==fn(a[k]['hyp']) for k in keys),len(keys)]
def stats(a):
 keys=sorted(a)
 x,y=([norm(a[k][z]) for k in keys] for z in ('ref','hyp'))
 non=[i for i,t in enumerate(x) if not digits(t) and not re.search(r'\d',t)]
 mixed=[k for k in keys if latin(a[k]['ref'])]
 phones=[k for k in keys if len(digits(a[k]['ref']))==11 and digits(a[k]['ref']).startswith('01')]
 nums=[k for k in keys if len(digits(a[k]['ref']))>=3 and k not in phones]
 return dict(normalized=errors(x,y),strict=errors([a[k]['ref'] for k in keys],[a[k]['hyp'] for k in keys]),without_detected_numbers=errors([x[i] for i in non],[y[i] for i in non]),remaining=len(non),latin=exact(a,mixed,latin),phones=exact(a,phones,digits),numbers=exact(a,nums,digits),exact=sum(i==j for i,j in zip(x,y)))
def paired(a,b):
 g=defaultdict(lambda:np.zeros(3))
 for k in a:
  assert a[k]['ref']==b[k]['ref'] and a[k]['seconds']==b[k]['seconds']
  ref=norm(a[k]['ref']).split()
  g[k.rsplit('/',1)[0]]+=np.array([len(ref)]+[Levenshtein.distance(ref,norm(r[k]['hyp']).split()) for r in (a,b)])
 arr=np.array(list(g.values()));r=np.random.default_rng(42).integers(0,len(arr),(5000,len(arr)))
 n,old,new=arr[r].sum(axis=1).T
 return np.percentile(100*(old-new)/n,[2.5,97.5]).round(2).tolist()
def measure(g):
 z=stats(g)
 times=defaultdict(list)
 for r in g.values():
  times['final'].append(r['final'])
  h=r['hyp'].split()[:1]
  ev=r['events']
  if ev and ev[0][0]<r['seconds']:times['first'].append(ev[0][0])
  for i,(t,v) in enumerate(ev):
   if t<r['seconds'] and h and all(u.split()[:1]==h for _,u in ev[i:]):
    times['stable'].append(t);break
 z['timing_ms']={k:np.round(1000*np.percentile(v,[50,95,99]),1).tolist() for k,v in times.items()}
 z['max_output_words']=max(len(r['hyp'].split()) for r in g.values())
 return z
out={}
for path in sorted(Path('evaluations/finetuned/5021').glob('*.jsonl')):
 if len(path.read_text().splitlines())!=100:continue
 a,b,c=[by_id(Path('evaluations')/d/path.name) for d in ['expanded','finetuned/5021','finetuned/5025']]
 assert len(a)==100 and a.keys()==b.keys()==c.keys()
 assert all(a[k]['ref']==b[k]['ref']==c[k]['ref'] and a[k]['seconds']==b[k]['seconds']==c[k]['seconds'] for k in a)
 d=out[path.stem]={label:measure(g) for label,g in zip(['Original','5021','5025'],[a,b,c])}
 d['different_outputs']=sum(b[k]['hyp']!=c[k]['hyp'] for k in a)
 d['gain_5021_vs_5025_pp_ci95']=paired(c,b)
 print(path.stem,[round(d[label]['normalized']['wer']*100,2) for label in ('Original','5021','5025')],d['different_outputs'],d['gain_5021_vs_5025_pp_ci95'])
json.dump(out,open('reports/steps.json','w'),indent=2)
with open('reports/steps.md','w') as w:
 print('# STT checkpoint comparison\n\n100 paired turns across 68 dialogues. Same references and durations checked in each condition. One offline client or five concurrent paced streams at 20 ms frames, 500 ms decode interval. Earlier original and 5025 runs used different GPU reservations and server loads. Final latency is measured from end of input for streaming and from submission for offline. Numbers written in digits and words are distinct under the baseline normalization.\n\n|Hz / codec / chunk seconds|Model|WER|CER|Exact /100|Latin /6|Numbers /11|First partial P50 ms|Final P50/P95/P99 ms|\n|---|---|---|---|---|---|---|---|---|',file=w)
 for name,d in out.items():
  for label in ['Original','5021','5025']:
   x=d[label];m=x['normalized'];t=x['timing_ms']
   print(f"|{name}|{label}|{m['wer']:.2%}|{m['cer']:.2%}|{x['exact']}|{x['latin'][0]}|{x['numbers'][0]}|{t.get('first',['—'])[0]}|{t['final']}|",file=w)
 print('\nLatin and numeric checks use exact sequences under a limited lexicon. The JSON includes paired 95% bootstrap intervals for WER reduction in percentage points using 5021 instead of 5025, grouped by dialogue. Positive favors 5021. A previously examined panel cannot provide independent confirmation of a new selection.',file=w)
