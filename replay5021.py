from bench import *
import asyncio,websockets,random,os
from pathlib import Path
tuned=os.getenv('ASR_MODEL')=='5021'
port=18121 if tuned else 18080
out=Path('evaluations/finetuned/5021' if tuned else 'evaluations/expanded');out.mkdir(exist_ok=True)
a=json.load(open('configs/candidates.json'))
rng=random.Random(222);rng.shuffle(a)
rows=[]
for p in sorted(set(r['producer'] for r in a)):
 b=[r for r in a if r['producer']==p]
 b.sort(key=lambda r:not bool(re.search('[a-zA-Z]|صفر|زيرو',r['text'])))
 for lo,hi in [(0,2.5),(2.5,4),(4,6),(6,60)]:
  rows.extend([r for r in b if lo<=r['duration_s']<hi][:5])
 for r in b:
  if len([t for t in rows if t['producer']==p])>=20:break
  if r not in rows:rows.append(r)
rng.shuffle(rows)
if tuned:
 rows=json.load(open('evaluations/expanded/pairs.json'))
 assert len(rows)==len(set(r['id'] for r in rows))==100
 assert not set(r['id'] for r in rows).intersection(json.loads(l)[0] for l in open('training/data/train.jsonl'))
json.dump(rows,open(out/'pairs.json','w'))
async def one(r,h,c,ch):
 x=(codec(audio(r,h),c)*32768).astype('<i2')
 async with websockets.connect(f'ws://127.0.0.1:{port}/asr',ping_timeout=120) as ws:
  await ws.send(json.dumps(dict(hz=h,chunk=ch,ref=r['text'])))
  start=now();events=[];step=h//50 if ch else len(x)
  async def send():
   for i in range(0,len(x),step):
    if ch:await asyncio.sleep(max(0,start+min(i+step,len(x))/h-now()))
    await ws.send(x[i:i+step].tobytes())
   await ws.send(b'')
  task=asyncio.create_task(send())
  async for msg in ws:
   d=json.loads(msg);t=now()-start
   if d['final']:break
   if d['text'] and (not events or events[-1][1]!=d['text']):events.append((t,d['text']))
  await task
  assert d['final']
  return dict(id=r['id'],ref=r['text'],hyp=d['text'],events=events,seconds=len(x)/h,final=t-(len(x)/h if ch else 0),hz=h,codec=c,chunk=ch)
async def main():
 for h,c,ch in [(8000,'pcm',0),(24000,'pcm',0),(8000,'pcm',.5),(24000,'pcm',.5),(8000,'alaw',.5),(8000,'ulaw',.5)]:
  path=out/f'{h}-{c}-{ch}.jsonl';done={json.loads(l)['id'] for l in open(path)} if path.exists() else set()
  todo=[r for r in rows if r['id'] not in done]
  async def worker():
   while todo:
    r=todo.pop();d=await one(r,h,c,ch)
    with open(path,'a') as f:print(json.dumps(d,ensure_ascii=False),file=f)
  await asyncio.gather(*(worker() for _ in range(5 if ch else 1)))
if __name__=='__main__':asyncio.run(main())
