import glob,json,tarfile,hashlib,io,soundfile as sf
from pathlib import Path
bad=set(json.load(open('reports/8k-exceptions.json'))['orphans'])
with open('reports/orphan-audio.jsonl','w') as w:
 for f in glob.glob('datasets/processed/stt_*jsonl'):
  if not any(json.loads(l)[0] in bad for l in open(f)):continue
  with tarfile.open('datasets/raw/8k/'+Path(f).stem) as t:
   for m in t:
    if m.name in bad:
     x,s=sf.read(io.BytesIO(t.extractfile(m).read()),dtype='float32')
     print(json.dumps([m.name,len(x)/s,s,x.ndim,hashlib.sha256(x).hexdigest(),m.size]),file=w)
