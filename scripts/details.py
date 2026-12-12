exec(open('scripts/score.py').read().split('for mode in')[0])
for path in glob.glob('evaluations/baseline/*/raw.jsonl'):
 with open(path.replace('raw','details'),'w') as w:
  for r in map(json.loads,open(path)):
   x,y=norm(r['ref']),norm(r['hyp'])
   r.update(normalized_ref=x,normalized_hyp=y,word_alignment=[vars(c) for c in jiwer.process_words(x,y).alignments[0]],update_intervals=np.diff([t for t,v in r['events']]).tolist())
   print(json.dumps(r,ensure_ascii=False),file=w)
