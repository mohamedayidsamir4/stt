import glob,json,os,io,collections
import numpy as np,soundfile as sf
from multiprocessing import Pool
idx={}
for f in sorted(glob.glob('datasets/processed/*.jsonl')):
 for n,d,flags,h,*p in map(json.loads,open(f)):
  if d:idx[n]=[os.path.basename(f)[:-6],*p,h,flags,d]
json.dump(idx,open('datasets/manifests/offsets.json','w'))
def envelope(n):
 tar,off,size,*_=idx[n]
 hz=8000 if n.endswith('wav') else 24000
 with open(f'datasets/raw/{hz//1000}k/'+tar,'rb') as f:
  f.seek(off);x,s=sf.read(io.BytesIO(f.read(size)),dtype='float32')
 step=s//100
 return np.log1p(1000*np.sqrt(np.mean(x[:len(x)//step*step].reshape(-1,step)**2,axis=1)))
def check(n):
 x,y=envelope(n+'.wav'),envelope(n+'.flac')
 l=min(len(x),len(y))
 if l<10:return n,-1
 x=x[:l]-x[:l].mean();y=y[:l]-y[:l].mean()
 return n,float(x@y/max(1e-10,np.linalg.norm(x)*np.linalg.norm(y)))
with Pool(10) as pool,open('reports/correlation.jsonl','w') as w:
 for r in pool.imap_unordered(check,[n[:-4] for n in idx if n.endswith('.wav') and n[:-4]+'.flac' in idx],chunksize=80):print(json.dumps(r),file=w)
