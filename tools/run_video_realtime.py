#!/usr/bin/env python3
"""Run finite local 24/12 realtime integration with the frozen model identity."""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import time
from run_video_single import digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['executable','delivery','inputs','identity-reference','run-dir']:
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--frames',type=int,default=336)
    p.add_argument('--stall-ms',type=int,default=0)
    p.add_argument('--stall-batch',type=int,default=3)
    a=p.parse_args()
    delivery=json.loads(a.delivery.read_text());manifest=json.loads((a.inputs/'video_manifest.json').read_text())
    previous=json.loads(a.identity_reference.read_text());engine=delivery['board_engine_already_present']
    libraries=delivery['original_verified_board_LD_PRELOAD'].split(':')
    if (not previous['artifact_identity_verified'] or previous['engine']!=engine or previous['libraries']!=libraries or
        previous['engine_sha256_expected']!=delivery['files_sha256'][delivery['engine']]):
        raise ValueError('Frozen model identity reference mismatch')
    if manifest['target_fps']!='24/1' or manifest['encoder']['bframes']!=0 or len(manifest['streams'])!=4:
        raise ValueError('Requires declared four-stream 24 FPS, no-B-frame inputs')
    if a.frames<2 or a.frames%2 or any(a.frames>s['frames'] for s in manifest['streams']):
        raise ValueError('Use an even declared prefix within all frozen inputs')
    a.run_dir.mkdir(parents=True,exist_ok=False)
    command=[str(a.executable.resolve()),'--engine',engine,'--output',str((a.run_dir/'result').resolve()),'--frames',str(a.frames),
             '--stall-ms',str(a.stall_ms),'--stall-batch',str(a.stall_batch)]
    streams=[]
    for slot,s in enumerate(manifest['streams']):
        video=str((a.inputs/s['video']).resolve());command+=['--stream',str(s['stream_id']),video]
        streams.append(dict(slot=slot,stream_id=s['stream_id'],video=video,video_sha256_from_manifest=s['sha256']))
    record=dict(command=command,engine=engine,engine_sha256_expected=previous['engine_sha256_expected'],libraries=libraries,
                artifact_identity_verified=True,artifact_identity_reference=str(a.identity_reference.resolve()),artifact_identity_rehashed=False,
                model_changed=False,model_accuracy_retested=False,source_fps=24,detection_fps=12,source_frames_per_stream=a.frames,
                source_timebase_status=manifest['source_timebase_status'],timebase_reason=manifest['timebase_reason'],
                video_manifest_sha256=digest(a.inputs/'video_manifest.json'),executable_sha256=digest(a.executable),streams=streams,
                stall_ms=a.stall_ms,stall_batch=a.stall_batch,scope='finite local source short test; no RTSP or long acceptance')
    env=os.environ.copy();env['LD_PRELOAD']=':'.join(libraries);code=1
    with (a.run_dir/'process.log').open('w') as log,(a.run_dir/'tegrastats.log').open('w') as telemetry:
        sampler=None;start=time.monotonic();before=resource.getrusage(resource.RUSAGE_CHILDREN)
        try:
            sampler=subprocess.Popen(['/usr/bin/tegrastats','--interval','1000'],stdout=telemetry,stderr=subprocess.STDOUT)
            code=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=max(45,a.frames/24+30)).returncode
        except Exception as error:record['error']=str(error)
        finally:
            use=resource.getrusage(resource.RUSAGE_CHILDREN)
            record['resources']=dict(elapsed_seconds=time.monotonic()-start,user_cpu_seconds=use.ru_utime-before.ru_utime,
                                     system_cpu_seconds=use.ru_stime-before.ru_stime,max_rss_kib=use.ru_maxrss,
                                     scope='whole process including load/warmup/drain')
            if sampler:
                sampler.terminate()
                try:sampler.wait(timeout=3)
                except subprocess.TimeoutExpired:sampler.kill();sampler.wait()
    record['exit_code']=code;(a.run_dir/'launch.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(dict(run_dir=str(a.run_dir),exit_code=code)));return code

if __name__=='__main__':raise SystemExit(main())
