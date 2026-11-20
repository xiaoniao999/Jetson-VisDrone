#!/usr/bin/env python3
"""Account every source frame/candidate and measure realtime freshness, no GPU/AP."""
import argparse
import csv
import json
from collections import Counter,defaultdict
from pathlib import Path
from review_video_single import require,stats


def review(directory):
    launch=json.loads((directory/'launch.json').read_text());run=directory/'result'
    summary=json.loads((run/'summary.json').read_text())
    require(launch['exit_code']==0 and summary['completed'],'Incomplete run')
    def rows(name):
        with (run/name).open() as f:return list(csv.DictReader(f))
    sources=rows('source_frames.csv');ticks=rows('sampling.csv');frames=rows('frames.csv');batches=rows('batches.csv')
    detections=[json.loads(line) for line in (run/'detections.jsonl').read_text().splitlines()]
    n=launch['source_frames_per_stream'];ns=len(launch['streams']);t0=summary['t0_raw_ns'];end=summary['input_window_end_raw_ns'];window=(end-t0)/1e9
    require(end==t0+n*10**9//24 and len(sources)==n*ns and len(ticks)==n//2,'Input/tick scope changed')
    require(summary['source_fps']==24 and summary['detection_fps']==12 and summary['batch']==4 and summary['contexts']==1,'Wrong contract')
    source_map={};selected_by_tick=defaultdict(set);counts=defaultdict(Counter);gate=[];decoded_age=[]
    for row in sources:
        r={k:(v if k=='outcome' else int(v)) for k,v in row.items()};sid,slot,fid=r['stream_id'],r['slot'],r['frame_id'];key=(sid,fid)
        require(key not in source_map and launch['streams'][slot]['stream_id']==sid and 0<=fid<n,'Source identity mismatch')
        source_map[key]=r
        require(r['scheduled_release_ns']==t0+fid*10**9//24 and abs(r['pts_ns']-fid*10**9//24)<=1,'Source grid/PTS shifted')
        clock=['scheduled_release_ns','decoder_submit_ns','decoder_output_ns','read_end_ns','published_ns']
        require(all(r[a]<=r[b] for a,b in zip(clock,clock[1:])),'Early decode or invalid source clocks')
        gate.append((r['decoder_submit_ns']-r['scheduled_release_ns'])/1e6);decoded_age.append((r['read_end_ns']-r['scheduled_release_ns'])/1e6)
        if r['selected']:
            require(r['outcome'] in ['fresh_result','late_result','overload_drop','expired_before_prepare','expired_before_inference'],'Selected candidate has no terminal outcome')
            tick=r['sampling_tick'];require(0<=tick<len(ticks) and slot not in selected_by_tick[tick],'Repeated sampling tick/slot')
            selected_by_tick[tick].add(slot)
            require(r['read_end_ns']<=r['sampled_ns']<=r['terminal_ns'] and r['sampled_ns']>=t0+tick*10**9//12,'Selection clock mismatch')
            if r['outcome'].startswith('expired_'):
                ttl=150 if r['outcome']=='expired_before_prepare' else 200
                require(r['terminal_ns']-r['scheduled_release_ns']>ttl*10**6,'Expired candidate within budget')
        else:require(r['outcome']=='planned_skip' and r['sampling_tick']==-1,'Unselected frame mixed into losses')
        counts[sid][r['outcome']]+=1
    for r in source_map.values():
        if r['selected']:
            available=[x['frame_id'] for x in source_map.values() if x['slot']==r['slot'] and x['published_ns']<=r['sampled_ns']]
            require(available and r['frame_id']==max(available),'Selected frame was not latest published at sampling time')
    for i,row in enumerate(ticks):
        tick={k:int(v) for k,v in row.items()};require(tick['tick']==i and tick['scheduled_ns']==t0+i*10**9//12,'Sample grid shifted')
        require(tick['actual_ns']>=tick['scheduled_ns'],'Early sampling')
        require(tick['selected_mask']==sum(1<<s for s in selected_by_tick[i]),'Sample/candidate count mismatch')
        if tick['missed_tick']:require(tick['selected_mask']==0,'Missed tick used for catch-up burst')
    require(len(frames)==len(detections)==summary['delivered'],'Delivery count mismatch')
    delivered_keys=set();members=defaultdict(list);per=defaultdict(list)
    for row,d in zip(frames,detections):
        r={k:int(v) for k,v in row.items()};key=(r['stream_id'],r['frame_id']);sr=source_map[key]
        require(key not in delivered_keys,'Duplicate delivery');delivered_keys.add(key)
        require(sr['selected'] and sr['batch_id']==r['batch_id'] and sr['sampling_tick']==r['sampling_tick'],'Candidate/delivery mismatch')
        for k in ['stream_id','frame_id','slot','batch_id','valid_mask','sampling_tick','scheduled_release_ns']:require(r[k]==d[k],'Detection identity mismatch')
        require(r['detections']==len(d['detections']),'Detection count mismatch')
        clocks=['scheduled_release_ns','decoder_submit_ns','decoder_output_ns','read_end_ns','sampled_ns','batch_selected_ns','preprocess_begin_ns','preprocess_end_ns','cpu_prepare_end_ns','expiry_check_ns','inference_submit_ns','inference_complete_ns','output_snapshot_end_ns','result_begin_ns','postprocess_end_ns','result_available_ns']
        require(all(r[a]<=r[b] for a,b in zip(clocks,clocks[1:])),'Result clock ordering')
        require(r['preprocess_begin_ns']-r['scheduled_release_ns']<=150000000,'Expired before prepare was processed')
        require(r['expiry_check_ns']-r['scheduled_release_ns']<=200000000,'Expired before inference was submitted')
        late=r['result_available_ns']-r['scheduled_release_ns']>300000000
        require(bool(r['late_result'])==late and sr['outcome']==('late_result' if late else 'fresh_result') and sr['terminal_ns']==r['result_available_ns'],'Late result hidden/misclassified')
        per[r['stream_id']].append(r);members[r['batch_id']].append(r)
    require(len(delivered_keys)==sum(c['fresh_result']+c['late_result'] for c in counts.values()),'Terminal deliveries missing')
    inferred=empty=0;last_complete=0;buffer_last={};result_last={}
    for i,row in enumerate(batches):
        b={k:float(v) if k.endswith('_ms') else int(v) for k,v in row.items()};require(b['batch_id']==i,'Batch IDs not contiguous')
        initial,prepared,submitted=[b[k] for k in ['initial_mask','prepared_mask','submitted_mask']]
        require(initial and not(prepared&~initial) and not(submitted&~prepared),'Invalid expiry masks')
        selected_sources=[r for r in source_map.values() if r['batch_id']==i]
        require(sum(1<<r['slot'] for r in selected_sources)==initial,'Prepared membership mismatch')
        require(sum(1<<r['slot'] for r in selected_sources if r['outcome']!='expired_before_prepare')==prepared,'Prepare expiration mask mismatch')
        require(sum(1<<r['slot'] for r in members[i])==submitted,'Submitted/output mask mismatch')
        if submitted:
            inferred+=1;require(b['inference_submit_ns']>=last_complete,'C1 GPU overlap');last_complete=b['inference_complete_ns']
            require(b['last_delivery_ns']==max(r['result_available_ns'] for r in members[i]),'Last batch delivery mismatch')
        else:
            empty+=1;require(b['inference_submit_ns']==b['inference_complete_ns']==0,'Empty batch submitted to GPU')
        for buffer,previous,begin in [(b['preparation_buffer_id'],buffer_last,b['batch_selected_ns']),
                                       (b['result_buffer_id'],result_last,b['expiry_check_ns'])]:
            require(buffer in (0,1) and begin>=previous.get(buffer,0),'In-flight buffer overwritten')
            previous[buffer]=max(b['last_delivery_ns'],b['result_begin_ns'])
    require(inferred==summary['inferred_batches'] and empty==summary['empty_batches'],'Batch totals mismatch')
    metrics=[];all_age=[]
    for stream in launch['streams']:
        sid=stream['stream_id'];rs=per[sid];fresh=[r for r in rs if not r['late_result']];c=counts[sid]
        selected=sum(c.values())-c['planned_skip'];loss=c['overload_drop']+c['expired_before_prepare']+c['expired_before_inference']+c['late_result']
        age=[(r['result_available_ns']-r['scheduled_release_ns'])/1e6 for r in rs];all_age+=age
        times=[r['result_available_ns'] for r in fresh];gaps=[(b-a)/1e6 for a,b in zip(times,times[1:])]
        # Include the beginning/end boundary in longest coverage silence too.
        coverage=[t0]+[min(end,max(t0,t)) for t in times if t<=end]+[end]
        selected_epochs=[int(t['tick']) for t in ticks if int(t['selected_mask'])&(1<<stream['slot'])]
        full_minutes=int(window//60);minute_fps=[sum(t0+k*60*10**9<=t<t0+(k+1)*60*10**9 for t in times)/60 for k in range(full_minutes)]
        metrics.append(dict(stream_id=sid,source_frames=n,selected=selected,outcomes=dict(c),missing_selection_ticks=n//2-len(selected_epochs),
            fresh_fps_within_input_window=sum(t<=end for t in times)/window,fresh_total=len(fresh),completed_total=len(rs),
            nonplanned_loss_fraction=loss/selected if selected else None,all_completed_age_ms=stats(age) if age else None,
            fresh_inter_delivery_ms=stats(gaps) if gaps else None,max_window_silence_ms=max(b-a for a,b in zip(coverage,coverage[1:]))/1e6,
            full_60_second_windows_fresh_fps=minute_fps))
    totals=Counter();[totals.update(c) for c in counts.values()];selected=sum(totals.values())-totals['planned_skip']
    last=summary['last_delivery_raw_ns'];fresh=totals['fresh_result']
    return dict(status='short_realtime_accounting_and_timing_verified',scope=summary['scope'],source_fps=24,detection_fps=12,
        model_changed=False,model_accuracy_retested=False,source_timebase_status=launch['source_timebase_status'],
        source_frames=n*ns,decoded_frames=len(sources),selected_candidates=selected,outcomes=dict(totals),missing_source_frames=0,
        candidate_inflight_at_end=0,duplicate_deliveries=0,early_decode_frames=0,shifted_source_schedule_frames=0,
        input_window_seconds=window,fresh_fps_including_drain=fresh/((max(end,last)-t0)/1e9),
        fresh_fps_within_input_window=sum(m['fresh_fps_within_input_window'] for m in metrics),
        all_completed_age_ms=stats(all_age) if all_age else None,per_stream=metrics,
        decoder_submit_lateness_ms=stats(gate),decoded_frame_age_ms=stats(decoded_age),
        sampling_lateness_ms=stats([(int(t['actual_ns'])-int(t['scheduled_ns']))/1e6 for t in ticks]),
        missed_sampling_ticks=sum(int(t['missed_tick']) for t in ticks),
        source_backpressure_contract='Decode publishers and fixed sampler never wait for inference; GPU stress test and source lateness are reported separately',
        inferred_batches=inferred,empty_batches=empty,submitted_mask_counts=dict(Counter(r['submitted_mask'] for r in batches)),
        stall_ms=summary['stall_ms'],normal_short_test=summary['stall_ms']==0,
        thirty_minute_acceptance='not_run',sixty_second_window_acceptance='not_available_for_this_short_run',
        sampling_business_loss_validation='not_run; no claim that 12FPS preserves small-target coverage',rtsp='not_implemented_in_this_step',
        limitations=['14/4 second bounded local reconstruction, not original encoded PTS or wireless latency',
                     'first sample at t0 can have no decoded frame; missing tick slots disclosed',
                     'metadata ledger stored for declared finite extent; image/candidate/batch buffers bounded',
                     'all completed results including late remain in age statistics; no mAP evaluation'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=review(a.run);a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ['status','source_frames','selected_candidates','outcomes','fresh_fps_including_drain','all_completed_age_ms']},indent=2))
if __name__=='__main__':main()
