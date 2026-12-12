import json,subprocess,concurrent.futures as cf,pathlib
def get(r):
 k,(id,n,s)=r
 assert pathlib.Path(n).name==n
 p=pathlib.Path('datasets/raw',k,n)
 if p.exists() and p.stat().st_size==int(s):return
 t=p.with_suffix(p.suffix+'.part')
 for i in range(3):
  if not subprocess.call(['curl','-fsSL','--max-time','120','-C','-','-o',str(t),'https://drive.usercontent.google.com/download?id='+id+'&export=download&confirm=t']) and t.stat().st_size==int(s):
   t.rename(p);return
 print('failed',p,flush=True)
rows=[(k,f) for k,v in json.load(open('reports/dataset_inventory.json')).items() for f in v]
print(len(rows),sum(int(f[2]) for k,f in rows),flush=True)
with cf.ThreadPoolExecutor(8) as pool:list(pool.map(get,sorted(rows,key=lambda a:(a[1][1].endswith('.tar'),a[1][1]))))
