import json,re,glob
a={r['id']:r for r in map(json.loads,open('datasets/splits/test.jsonl')) if r['paired']}
for f in glob.glob('datasets/processed/*.jsonl'):
 for n,d,flags,h,*p in map(json.loads,open(f)):
  k,e=n.rsplit('.',1)
  if k in a and not flags:a[k][e]=[f.split('/')[-1][:-6],*p]
b=[r for r in a.values() if 'wav' in r and 'flac' in r]
print(len(b))
for i,r in enumerate(b):
 if i<6 or re.search('صفر|زيرو|[A-Za-z]',r['text']):print(i,r['duration_s'],r['text'])
json.dump(b,open('configs/candidates.json','w'))
