exec(open('bench.py').read())
rows=json.load(open('configs/pilot.json'))[:3]+json.load(open('configs/extra.json'))
for n in (2,4,8):
 for hz,c,ch in [(8000,'pcm',.5),(8000,'alaw',.5),(8000,'ulaw',.5),(24000,'pcm',.5),(8000,'pcm',0),(24000,'pcm',0)]:
  save(run((rows*2)[:n],hz,c,ch))
