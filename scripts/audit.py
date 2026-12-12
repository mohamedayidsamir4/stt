import tarfile,json,time,io,os,hashlib
import numpy as np,soundfile as sf
from pathlib import Path
from multiprocessing import Pool
root=Path('datasets/raw')
meta={r['clip']:r for f in root.glob('*/manifest*jsonl') for r in map(json.loads,open(f))}
out=Path('datasets/processed')
def audit(path):
 dest=out/(path.name+'.jsonl')
 with tarfile.open(path) as tar,open(str(dest)+'.tmp','w') as w:
  for m in tar:
   if not m.isfile():continue
   n=m.name
   try:
    r=meta[n]; data=tar.extractfile(m).read()
    with sf.SoundFile(io.BytesIO(data)) as f:
     x=f.read(dtype='float32')
     assert f.channels==1 and f.samplerate==r['sample_rate'] and f.subtype=='PCM_16' and len(x)==len(f)>0 and m.size==r['bytes']
     d=len(x)/f.samplerate
     flags=[]
     if abs(d-r['duration_s'])>.021 or abs(r['end']-r['start']-d)>.025:flags.append('duration')
     if not n.endswith('_'+r['speaker']+'.'+n.split('.')[-1]):flags.append('speaker')
     if abs(x.mean())>.02:flags.append('dc')
     if (abs(x)>.999).mean()>.001:flags.append('clip')
     if x.std()<.001:flags.append('quiet')
     if d<.3 or d>20 or len(r['text'])/d>30:flags.append('length')
     print(json.dumps([n,d,flags,hashlib.sha256(x).hexdigest(),m.offset_data,m.size]),file=w)
   except Exception as e:print(json.dumps([n,0,['error',str(e)],None]),file=w)
 os.replace(str(dest)+'.tmp',dest)
paths=[root/k/n for k,v in json.load(open('reports/dataset_inventory.json')).items() for _,n,s in v if n.endswith('.tar')]
with Pool(5) as pool:
 while True:
  pending=[p for p in paths if not (out/(p.name+'.jsonl')).exists()]
  if not pending:break
  pool.map(audit,[p for p in pending if p.exists()])
  time.sleep(3)
