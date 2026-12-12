import json
d=json.load(open('reports/expanded.json'))
assert len(d)==6 and all(v['n']==100 for v in d.values())
with open('reports/expanded.md','w') as w:
 print('''# Original model paired evaluation
100 paired turns across 68 dialogues, 20 per producer. Duration strata with deliberate enrichment for numbers and Latin tokens. Not a random corpus estimate. Offline uses one session. Streaming uses five paced WebSocket clients with independent state and serialized inference, 20 ms frames, 500 ms chunks. Client timing includes queueing and transport. First partial and stable-word times exclude missing emissions. Final timing starts at scheduled audio end for streaming, at submission for offline. Normalization preserves digit vs spoken-word differences.

|Rate / codec / chunk seconds|WER|CER|First partial P50 ms|Stable first word P50 ms|Final P50/P95/P99 ms|
|---|---|---|---|---|---|''',file=w)
 for k,v in sorted(d.items()):
  print('|',k,'| %.2f%% | %.2f%% |'%(100*v['wer'],100*v['cer']),v['partial'][0] if v['partial'] else '—','|',v['stable'][0] if v['stable'] else '—','|',v['final'],'|',file=w)
