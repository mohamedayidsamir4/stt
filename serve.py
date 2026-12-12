import uvicorn,soxr,numpy as np,jiwer,asyncio
from fastapi import FastAPI,WebSocket
from fastapi.responses import FileResponse
from time import perf_counter as clock
app=FastAPI()
lock=asyncio.Lock()
@app.get('/')
def home():return FileResponse('playground/index.html')
@app.websocket('/asr')
async def socket(ws:WebSocket):
 if ws.headers.get('origin') not in ('http://127.0.0.1:18080','http://localhost:8080','http://127.0.0.1:8080',None):return await ws.close()
 await ws.accept()
 cfg=await ws.receive_json()
 hz=cfg['hz'];chunk=cfg['chunk']
 assert hz in [8000,24000] and chunk in [0,.25,.5,1,2]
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
uvicorn.run(app,host='127.0.0.1',port=18080)
