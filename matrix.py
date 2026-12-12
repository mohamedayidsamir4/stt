exec(open('bench.py').read())
def matrix(rows):
 for hz in [8000,24000]:
  for lang in [None,'Arabic']:
   for r in rows:save(run([r],hz,lang=lang))
 for hz,c in [(8000,'pcm'),(24000,'pcm'),(8000,'alaw'),(8000,'ulaw')]:
  for r in rows:save(run([r],hz,c,.5))
  if hz==8000:
   for i,r in enumerate(rows):
    if r['text']:save(run([r],hz,c,.5,stress=True))
