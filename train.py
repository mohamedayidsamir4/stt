import os,sys,io,json,math,random,time,shutil
from pathlib import Path
import numpy as np,soundfile as sf,soxr,torch
from torch.utils.tensorboard import SummaryWriter
from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
sys.path.insert(0,'upstream/finetuning')
import qwen3_asr_sft as sft

def load(spec,sr=16000):
 name,offset,size=spec
 hz=24000 if name.startswith('stt24') else 8000
 with open(f'datasets/raw/{hz//1000}k/'+name,'rb') as f:
  f.seek(offset);x,s=sf.read(io.BytesIO(f.read(size)),dtype='float32')
 assert hz==s
 return soxr.resample(x,s,sr)

def checkpoint(name):
 path=root/name
 temp=root/(name+'.tmp')
 temp.mkdir(exist_ok=True)
 model.save_pretrained(temp,save_embedding_layers=False)
 torch.save(dict(opt=opt.state_dict(),step=step,best=best,best_step=best_step,wide=wide,wide_step=wide_step,rng=torch.cuda.get_rng_state()),temp/'resume.pt')
 (temp/'metrics.json').write_text(json.dumps(info))
 dest=root/(name+'-'+str(step))
 if dest.exists():dest=root/(name+'-'+str(step)+'-'+str(time.time_ns()))
 temp.rename(dest)
 link=root/(name+'.link')
 link.unlink(missing_ok=True)
 link.symlink_to(dest.name)
 link.replace(path)

def batch(rows,epoch=0):
 items=[dict(audio=opts[epoch%len(opts)],target='language Arabic<asr_text>'+text.strip(),prefix_text=prefix) for k,opts,text,d in rows]
 b=collate(items)
 assert (b['labels']!=-100).any(dim=1).all()
 return {k:x.cuda().to(torch.bfloat16) if x.is_floating_point() else x.cuda() for k,x in b.items()}

def loss(b):
 with torch.autocast('cuda',dtype=torch.bfloat16):
  l=model(**b,use_cache=False).loss
 if not torch.isfinite(l):raise FloatingPointError('Nonfinite loss')
 return l

@torch.no_grad()
def evaluate(batches):
 model.eval()
 total=count=0
 for b in batches:
  n=int((b['labels'][:,1:]!=-100).sum())
  total+=loss(b).item()*n;count+=n
 model.train()
 return total/count

if __name__=='__main__':
 torch.manual_seed(231)
 sft.load_audio=load
 root=Path('training/checkpoints');root.mkdir(exist_ok=True)
 wrapper=sft.Qwen3ASRModel.from_pretrained('models/original',dtype=torch.bfloat16,device_map=None)
 proc=wrapper.processor;proc.tokenizer.padding_side='right'
 prefix=sft.make_preprocess_fn_prefix_only(proc)(dict(audio='',text=''))['prefix_text']
 collate=sft.DataCollatorForQwen3ASRFinetuning(processor=proc,sampling_rate=16000)
 sft.patch_outer_forward(wrapper.model)
 model=get_peft_model(wrapper.model,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=r'thinker\.model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)'))
 model.print_trainable_parameters()
 params=[p for p in model.parameters() if p.requires_grad]
 assert sum(p.numel() for p in params)==6422528
 model.cuda().train()
 opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=.01,fused=True)
 data,valid=[list(map(json.loads,open('training/data/'+split+'.jsonl'))) for split in ('train','validation')]
 total=len(data)*3//2;bs=8;acc=8;stride=bs*acc;steps=math.ceil(total/stride)
 order=[]
 for epoch in [0,1]:
  ids=list(range(len(data)));random.Random(231+epoch).shuffle(ids)
  if epoch:ids=ids[:len(data)//2]
  for i in range(0,len(ids),stride*4):
   order.extend((epoch,j) for j in sorted(ids[i:i+stride*4],key=lambda j:data[j][3]))
 probe=[batch(valid[i:i+bs]) for i in range(0,16,bs)]
 step=best_step=wide_step=0;best=wide=float('inf')
 paths=[root/n for n in ('latest','best','best-wide') if (root/n/'resume.pt').exists()]
 if paths:
  from safetensors.torch import load_file
  path=max(paths,key=lambda p:json.loads((p/'metrics.json').read_text())['step'])
  state=torch.load(path/'resume.pt',map_location='cpu',weights_only=True)
  set_peft_model_state_dict(model,load_file(path/'adapter_model.safetensors'))
  opt.load_state_dict(state['opt']);torch.cuda.set_rng_state(state['rng'])
  step,best,best_step,wide,wide_step=[state[k] for k in ('step','best','best_step','wide','wide_step')]
 writer=SummaryWriter('training/events/telephone-lora',flush_secs=5)
 print('steps',steps,'resuming',step,'samples',total)
 if not step:
  initial=evaluate(probe);print('baseline',initial);writer.add_scalar('loss/validation_16',initial,0)
 for step in range(step+1,steps+1):
  t=time.monotonic();group=order[(step-1)*stride:step*stride]
  lr=5e-5*min(step/150,1)*(.1+.9*(1+math.cos(math.pi*max(0,step-150)/(steps-150)))/2)
  for g in opt.param_groups:g['lr']=lr
  opt.zero_grad(set_to_none=True);train=0
  for i in range(0,len(group),bs):
   rows=[(k,[opts[e%len(opts)]],txt,d) for e,j in group[i:i+bs] for k,opts,txt,d in [data[j]]]
   l=loss(batch(rows))*len(rows)/len(group);l.backward();train+=l.item()
  norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
  opt.step()
  val=evaluate(probe)
  improved=val<best
  if improved:best,best_step=val,step
  info=dict(step=step,epoch=min(step*stride,total)/len(data),train=train,validation=val,best=best,best_step=best_step,lr=lr,grad=float(norm),peakGiB=torch.cuda.max_memory_allocated()/2**30)
  if step==1 or step%250==0 or step==steps:
   print("Full validation starting",step,flush=True)
   bigger=evaluate(batch(valid[i:i+bs]) for i in range(0,len(valid),bs))
   info['validation_full']=bigger
   if bigger<wide:
    wide,wide_step=bigger,step
    checkpoint('best-wide')
  info.update(best_full=wide,best_full_step=wide_step,seconds=time.monotonic()-t)
  if improved:checkpoint('best')
  if step==1 or step%100==0 or step==steps:checkpoint('latest')
  for tag,value in info.items():writer.add_scalar('metrics/'+tag,value,step)
  writer.add_scalar('loss/validation_16',val,step)
  writer.add_scalar('loss/train',train,step)
  writer.flush()
  with open('training/history.jsonl','a') as f:print(json.dumps(info),file=f)
  print(json.dumps(info))
 writer.close()
