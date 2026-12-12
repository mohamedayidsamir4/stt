import time,json,io,audioop,soxr,threading,queue,re
import soundfile as sf,numpy as np,pynvml as nv
from time import perf_counter as now
nv.nvmlInit()
gpu=nv.nvmlDeviceGetHandleByIndex(0)
def audio(r,hz):
 if r['id']=='silence':return np.zeros(hz*2,'f')
 name,off,size=r['wav' if hz==8000 else 'flac']
 with open(f'datasets/raw/{hz//1000}k/'+name,'rb') as f:
  f.seek(off);x,s=sf.read(io.BytesIO(f.read(size)),dtype='float32');assert s==hz
 return x
def codec(x,c):
 b=(x.clip(-1,.99996)*32768).round().astype('<i2').tobytes()
 if c!='pcm':b=getattr(audioop,c+'2lin')(getattr(audioop,'lin2'+c)(b,2),2)
 return np.frombuffer(b,'<i2').astype('f')/32768
def run(rows,hz,c='pcm',chunk=0,lang=None,stress=False,frame=20):
 q=queue.Queue();states=[];stats=[];streams=[];duration=[]
 for i,r in enumerate(rows):
  x=audio(r,hz)
  if stress and r['text']:
   y=audio(rows[(i+1)%len(rows)],hz)
   m=len(x)//2;x=np.insert(x,m,np.zeros(hz//2))
   x+=np.random.default_rng(i).normal(0,x.std()*.16,len(x))
   x[m:m+hz//3]+=.4*np.resize(y,hz//3)
  duration.append(len(x)/hz)
  streams.append(soxr.ResampleStream(hz,16000,1))
  states.append(model.init_streaming_state(chunk_size_sec=chunk,language=lang) if chunk else None)
  stats.append(dict(id=r['id'],ref=r['text'],hz=hz,codec=c,chunk=chunk,lang=lang,stress=stress,frame=frame,n=len(rows),seconds=len(x)/hz,events=[],compute=0,resample=0,late=0))
  def send(i=i,x=x):
   step=hz*frame//1000 if chunk else len(x)
   for j in range(0,len(x),step):
    end=min(j+step,len(x));due=start+(end/hz if chunk else 0)
    time.sleep(max(0,due-now()))
    q.put((i,x[j:end],end==len(x),now()-due))
  stats[i]['send']=threading.Thread(target=send)
 start=now()
 for d in stats:d.pop('send').start()
 left=len(rows)
 while left:
  i,x,last,late=q.get();d=stats[i];s=states[i];d['late']=max(d['late'],late)
  t=now();z=streams[i].resample_chunk(codec(x,c),last=last);d['resample']+=now()-t
  if chunk:
   if len(z):model.streaming_transcribe(z,s)
   if s.text and (not d['events'] or d['events'][-1][1]!=s.text):d['events'].append((now()-start,s.text))
   if last:model.finish_streaming_transcribe(s)
   hyp=s.text
  else:hyp=model.transcribe(audio=(z,16000),language=lang)[0].text
  d['compute']+=now()-t
  if last:
   left-=1;elapsed=now()-start
   d.update(hyp=hyp,final=elapsed-(duration[i] if chunk else 0),rtf=d['compute']/duration[i],gpuMiB=nv.nvmlDeviceGetMemoryInfo(gpu).used/2**20)
   ev=[(t,v) for t,v in d['events'] if t<duration[i]]
   d['partial']=ev[0][0] if ev else None
   d['stable']=next((t for t,v in ev if hyp.split() and all(u.split()[:1]==hyp.split()[:1] for a,u in d['events'] if a>=t)),None)
 return stats
def save(rs):
 for d in rs:
  mode='streaming' if d['chunk'] else 'offline'
  with open('evaluations/baseline/'+mode+'/raw.jsonl','a') as f:print(json.dumps(d,ensure_ascii=False),file=f)
  print(d['id'],d['hz'],d['codec'],d['chunk'],round(d['final'],3),d['hyp'][:60])
