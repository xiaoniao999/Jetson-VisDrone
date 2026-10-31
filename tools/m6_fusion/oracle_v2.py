"""Keep native Half boundaries in the standalone diagnostic reference."""
from pathlib import Path
import json,subprocess,os,time,hashlib
r=Path(__file__).resolve().parents[1];ready=json.loads((r/'READY.json').read_text())
for n,h in ready['external'].items():assert hashlib.sha256(Path(n).read_bytes()).hexdigest()==h
env=dict(os.environ,LD_PRELOAD=ready['LD_PRELOAD']+':'+str(r/'build/libm6_residual_pack.so'),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
d=r/'oracle_v2';logs=d/'logs';logs.mkdir(exist_ok=False)
for i in range(4):
 cmd=[ready['builder'],str(d/f'graphs/oracle_{i}_reference.onnx'),str(d/f'build/oracle_{i}_reference'),'chw32,chw32'+(',chw32' if i%2 else ''),'chw32,linear,linear']
 (logs/f'{i}.command.json').write_text(json.dumps(cmd));start=time.time_ns()
 with (logs/f'{i}.stdout').open('x')as so,(logs/f'{i}.stderr').open('x')as se:q=subprocess.run(cmd,env=env,stdout=so,stderr=se,timeout=1200)
 (logs/f'{i}.execution.json').write_text(json.dumps(dict(returncode=q.returncode,start_ns=start,end_ns=time.time_ns())))
 assert q.returncode==0,i
 print('boundary oracle',i,'built',flush=True)
