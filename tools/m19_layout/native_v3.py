"""Use SASS-identical standalone kernel to avoid TRT standalone-plugin format gap."""
from pathlib import Path
import os,json,hashlib,subprocess,time,re
read=lambda f:json.loads(f.read_text())
def sha(f):
    with Path(f).open('rb')as s:return hashlib.file_digest(s,'sha256').hexdigest()
def write(f,v):
    with f.open('x')as s:json.dump(v,s,indent=2)
def main():
    r=Path(__file__).resolve().parents[1];old=read(r/'READY.json');v2=read(r/'V2_READY.json');v3=read(r/'V3_READY.json')
    for items in [old['files'],v2['files'],v2['reused_board_files'],v3['files']]:
        for n,h in items.items():assert sha(r/n)==h,n
    for n,h in old['external'].items():assert sha(n)==h,n
    assert json.loads(subprocess.check_output([old['property_probe']],text=True))==old['device']
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:name=Path(os.fsdecode(f.read_bytes().split(b'\0')[0])).name
        except OSError:continue
        assert name not in ['trtexec','optimization_runner','ncu','nsys','p3_cache_builder','check_native','check_and_screen'],'GPU work active'
    d=r/'resume_v3';d.mkdir(exist_ok=False);env=dict(os.environ,LD_PRELOAD=old['LD_PRELOAD'],OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENCV_FOR_THREADS_NUM='4',PYTHONDONTWRITEBYTECODE='1')
    def run(name,cmd):
        cmd=list(map(str,cmd));write(d/(name+'.command.json'),cmd);start=time.time_ns()
        with(d/(name+'.log')).open('x')as log:q=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=600)
        write(d/(name+'.execution.json'),dict(returncode=q.returncode,start_ns=start,end_ns=time.time_ns()));assert q.returncode==0,name;print(name,'pass',flush=True)
    run('compile_harness',['/usr/local/cuda/bin/nvcc','-std=c++17','-O3','-arch=sm_87','-lineinfo','-I/usr/include/aarch64-linux-gnu',r/'source/check_and_screen.cu','-lnvinfer','-lnvinfer_plugin','-o',d/'check_and_screen'])
    for name,binary in [('library_sass',r/'build/libm19_layout.so'),('harness_sass',d/'check_and_screen')]:run(name,['/usr/local/cuda/bin/cuobjdump','--dump-sass',binary])
    function='_ZN19visdrone_m19_layout13copyM19ToHWC8EPK5uint4PS0_j'
    def code(f):
        body=f.read_text().split('Function : '+function,1)[1].split('Function :',1)[0]
        return [''.join(x.split())for x in body.splitlines()if re.search(r'/\*(?:[0-9a-fA-F]{4,}|0x[0-9a-fA-F]+)\*/',x)]
    a,b=code(d/'library_sass.log'),code(d/'harness_sass.log');assert len(a)>20 and a==b,'Device SASS differs'
    write(d/'SASS_IDENTITY.json',dict(status='exact_PC_instruction_encoding_match',lines=len(a),library_sha256=sha(r/'build/libm19_layout.so'),harness_sha256=sha(d/'check_and_screen'),canonical_sha256=hashlib.sha256('\n'.join(a).encode()).hexdigest()))
    run('reference_c768',[old['builder'],r/'graphs/c768_reference.onnx',r/'build/c768_reference','chw32','hwc8'])
    run('bits_and_common_graph_screen',[d/'check_and_screen',r,d/'results'])
    write(d/'COMPLETE.json',dict(status='source_bound_micro_check_complete',no_full_module=True,no_model_adoption=True))
if __name__=='__main__':main()
