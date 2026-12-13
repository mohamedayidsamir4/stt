import os,runpy
os.environ['VLLM_WORKER_MULTIPROC_METHOD']='spawn'
if __name__=='__main__':
 from qwen_asr import Qwen3ASRModel
 model=Qwen3ASRModel.LLM(model='models/finetuned/step-5021',gpu_memory_utilization=.255,max_model_len=4096,enforce_eager=True,max_new_tokens=128)
 runpy.run_path('warm.py',init_globals={'model':model})
 runpy.run_path('serve.py',init_globals={'model':model,'port':18121})
