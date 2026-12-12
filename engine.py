import faulthandler,signal
faulthandler.register(signal.SIGUSR1)
import os
os.environ['VLLM_WORKER_MULTIPROC_METHOD']='spawn'
if __name__=='__main__':
 from qwen_asr import Qwen3ASRModel
 import time
 start=time.monotonic()
 model=Qwen3ASRModel.LLM(model='models/original',gpu_memory_utilization=float(os.getenv('ASR_GPU_FRACTION','.33')),max_model_len=4096,enforce_eager=True,max_new_tokens=128)
 print('READY',time.monotonic()-start,flush=True)
 import runpy
 while True:
  if os.path.exists('job'):
   os.rename('job','running')
   try:runpy.run_path(open('running').read().strip(),init_globals={'model':model})
   except Exception:
    import traceback
    traceback.print_exc()
   os.rename('running','done')
  time.sleep(.2)
