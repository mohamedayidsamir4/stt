from pathlib import Path
import torch,shutil,json
from qwen_asr import Qwen3ASRModel
from peft import PeftModel
from safetensors.torch import load_file,save_file
src=Path('models/original');dst=Path('models/finetuned/step-5025')
ck=Path('training/checkpoints/best-wide-5025')
assert json.load(open(ck/'metrics.json'))['step']==5025
base=Qwen3ASRModel.from_pretrained(str(src),dtype=torch.float32,device_map=None).model
wrapped=PeftModel.from_pretrained(base,str(ck))
assert sum(hasattr(m,'lora_A') for m in wrapped.modules())==112
model=wrapped.merge_and_unload(safe_merge=True).bfloat16()
old=load_file(src/'model.safetensors')
new={k:model.state_dict()[k].contiguous() for k in old}
changed=[k for k in old if not torch.equal(old[k],new[k])]
assert len(changed)==112 and all('thinker.model.layers.' in k and '.self_attn.' in k for k in changed)
dst.mkdir()
for p in src.iterdir():
 if p.is_file() and p.suffix in ('.json','.txt'):shutil.copyfile(p,dst/p.name)
save_file(new,dst/'model.safetensors',metadata={'format':'pt'})
print('verified',len(new),len(changed))
