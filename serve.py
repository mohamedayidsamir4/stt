import uvicorn,soxr,numpy as np,jiwer,asyncio
from fastapi import FastAPI,WebSocket,WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pathlib import Path
import re,websockets
local_port=globals().get('port',18080)
from time import perf_counter as clock
app=FastAPI()
lock=asyncio.Lock()
import pynvml as nv
nv.nvmlInit()
gpu=nv.nvmlDeviceGetHandleByIndex(0)
@app.get('/gpu')
def gpu_status():
 mem=nv.nvmlDeviceGetMemoryInfo(gpu)
 return dict(name=nv.nvmlDeviceGetName(gpu),load=nv.nvmlDeviceGetUtilizationRates(gpu).gpu,used=round(mem.used/2**30,2),total=round(mem.total/2**30,2))

async def continuous(ws,cfg,hz,chunk):
 stream=soxr.ResampleStream(hz,16000,1)
 pieces=[];confirmed=[];count=length=quiet=0;state=None;pending=''
 def transcribe(x):
  return model.transcribe(audio=(x,16000))[0].text
 async def commit():
  nonlocal pieces,length,state,pending,quiet
  if length:
   x=np.concatenate(pieces)
   if np.max(np.abs(x))>.001:
    async with lock:
     text=await asyncio.to_thread(transcribe,x)
    if text.strip():confirmed.append(text.strip())
  pieces=[];length=quiet=0;state=None;pending=''
 sent=0
 while True:
  buf=await ws.receive_bytes()
  t=clock();count+=len(buf)//2
  x=stream.resample_chunk(np.frombuffer(buf,'<i2').astype('f')/32768,last=not buf)
  if len(x):
   silent=np.mean(x*x)<.00001
   if length or not silent:
    pieces.append(x);length+=len(x)
    quiet=quiet+len(x) if silent else 0
    if length>=16000*(10 if chunk else 16) or (quiet>=10400 and length>16000):
     await commit()
    elif chunk:
     if state is None:state=model.init_streaming_state(chunk_size_sec=chunk)
     if len(state.buffer)+len(x)>=state.chunk_size_samples:
      async with lock:await asyncio.to_thread(model.streaming_transcribe,x,state)
     else:model.streaming_transcribe(x,state)
     if state.text.strip():pending=state.text
  if not buf:await commit()
  delta=' '.join(confirmed[sent:]);sent=len(confirmed)
  result=dict(audio=count/hz,text=pending,commit=delta,final=not buf,ms=round(1000*(clock()-t)))
  if not buf:
   result['text']=' '.join(confirmed)
   if cfg.get('ref','').strip():
    result.update(WER=jiwer.wer(cfg['ref'],result['text']),CER=jiwer.cer(cfg['ref'],result['text']))
  await ws.send_json(result)
  if not buf:break
 await ws.close()

@app.get('/')
def home():
 html=Path('playground/index.html').read_text().replace('__LOCAL_MODEL__',str(local_port-18080))
 return HTMLResponse(html,headers={'Cache-Control':'no-store'})
@app.websocket('/asr')
async def socket(ws:WebSocket):
 try:await handle(ws)
 except WebSocketDisconnect:return
async def handle(ws):
 origin=ws.headers.get('origin')
 if origin is not None and not re.fullmatch(r'https?://(?:localhost|127[.]0[.]0[.]1|\[::1\])(?::[0-9]{1,5})?',origin):
  return await ws.close()
 if ws.query_params.get('model')==str(18081-local_port):
  other=18081 if local_port==18080 else 18080
  await ws.accept()
  try:
   async with websockets.connect(f'ws://127.0.0.1:{other}/asr',open_timeout=5) as peer:
    await peer.send(await ws.receive_text())
    while True:
     data=await ws.receive_bytes()
     await peer.send(data)
     await ws.send_text(await peer.recv())
     if not data:break
   return await ws.close()
  except (OSError,websockets.exceptions.WebSocketException,TimeoutError):
   return await ws.close(code=1011,reason="Model unavailable")
 await ws.accept()
 cfg=await ws.receive_json()
 hz=cfg['hz'];chunk=cfg['chunk']
 assert hz in [8000,24000] and chunk in [0,.25,.5,1,2]
 if cfg.get('continuous'):return await continuous(ws,cfg,hz,chunk)
 stream=soxr.ResampleStream(hz,16000,1)
 state=model.init_streaming_state(chunk_size_sec=chunk) if chunk else None
 parts=[];count=0;prev=''
 def infer(x):
  if chunk:model.streaming_transcribe(x,state);return state.text
  return model.transcribe(audio=(x,16000))[0].text
 while True:
  buf=await ws.receive_bytes()
  t=clock()
  count+=len(buf)//2
  if count>hz*60:await ws.close(code=1009);return
  x=stream.resample_chunk(np.frombuffer(buf,'<i2').astype('f')/32768,last=not buf)
  async with lock:
   if not chunk:parts.append(x)
   elif len(x):prev=await asyncio.to_thread(infer,x)
   if not buf:
    if chunk:await asyncio.to_thread(model.finish_streaming_transcribe,state);prev=state.text
    else:prev=await asyncio.to_thread(infer,np.concatenate(parts))
  result=dict(audio=count/hz,text=prev,final=not buf,ms=round(1000*(clock()-t)))
  if not buf and cfg['ref'].strip():
   result.update(WER=jiwer.wer(cfg['ref'],prev),CER=jiwer.cer(cfg['ref'],prev))
  await ws.send_json(result)
  if not buf:break
 await ws.close()
uvicorn.run(app,host='127.0.0.1',port=globals().get('port',18080))
