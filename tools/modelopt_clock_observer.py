"""Read-only bounded clock/NTP observer; no CUDA or system settings changed."""
from pathlib import Path
import time,json,subprocess,sys,argparse
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--stop-file',type=Path,required=True);parser.add_argument('--maximum-seconds',type=int,default=3600);args=parser.parse_args()
output=args.output;output.mkdir(exist_ok=False)
start=time.monotonic();next_bus=0
with (output/'samples.jsonl').open('x') as f:
 while time.monotonic()-start<args.maximum_seconds and not args.stop_file.exists():
  raw0=time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW);mono=time.monotonic_ns();raw1=time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
  d=dict(raw_before_ns=raw0,monotonic_ns=mono,raw_after_ns=raw1,realtime_ns=time.time_ns())
  if time.monotonic()-start>=next_bus:
   d['ntp_properties']={}
   for name in ['NTPMessage','Frequency']:
    a=time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW);q=subprocess.run(['busctl','--json=short','get-property','org.freedesktop.timesync1','/org/freedesktop/timesync1','org.freedesktop.timesync1.Manager',name],capture_output=True,text=True,timeout=3);b=time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    d['ntp_properties'][name]=dict(raw_before_ns=a,raw_after_ns=b,returncode=q.returncode,stdout=q.stdout,stderr=q.stderr)
   next_bus=time.monotonic()-start+5
  f.write(json.dumps(d)+'\n');f.flush();time.sleep(1)
(output/'FINISHED.txt').write_text('Read-only observer stopped or reached 3600-second bound; not performance acceptance.\n')
print('Read-only clock observer finished.',flush=True)
