"""Read back native artifacts and report this rejection screen without FPS claims."""
from pathlib import Path
import argparse, hashlib, json, statistics

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def review(root):
    native=root/'native_pull';d=native/'diagnostic';manifest=read(d/'artifact_sha256.json')
    for n,h in manifest.items(): assert sha(d/n)==h,n
    done=read(d/'COMPLETE.json');assert len(done['rows'])==12 and done['assets_unchanged']
    ready=read(native/'NATIVE_READY.json')
    for n,h in ready['files'].items(): assert sha(native/n)==h,n
    built=read(native/'build/COMPLETE.json')
    for n,h in built['engines'].items(): assert sha(native/'build'/n)==h,n
    assert sha(native/'build/libconv35_window_pack.so')==built['library_sha256']
    current=read(native/'build/CURRENT_REFERENCE.json')
    assert sha(native/'build/conv3_reference_current/model.engine')==current['engine_sha256']
    numerics=read(native/'qualification/COMPLETE.json');assert numerics['all_outputs_bitexact']
    for q in numerics['results']:
        p=native/f'qualification/conv{q["index"]}_{q["fixture"]}'
        for label,h in q['output_sha256'].items(): assert sha(p/(label+'.cls.bin'))==h
        assert sha(p/'a.bin')==q['input_sha256']
        assert (p/'pack.cls.bin').read_bytes()==(p/'expected_pack.bin').read_bytes()
        if q['index']==3: assert (p/'reference_current.cls.bin').read_bytes()==(p/'candidate.cls.bin').read_bytes()
    cases=[]
    for i,tactic in [(3,'0x698ab7d6de17ffeb'),(5,'0xad8a45d1c06da185')]:
        reference='conv3_reference_current' if i==3 else 'conv5_reference'
        layers=read(native/f'build/{reference}/layers.json')['Layers']
        assert len(layers)==1 and layers[0]['TacticValue']==tactic
        rounds=[];groups={label:[] for label in ['reference','candidate']}
        for j,label in enumerate(['reference','candidate','candidate','reference'],1):
            name=f'conv{i}_{j:02d}_{label}';p=d/name
            e=read(p/'execution.json');assert e['returncode']==0
            log=(p/'run.log').read_text();assert '&&&& PASSED TensorRT.trtexec' in log
            assert 'Using values loaded from '+ready['fixtures'][str(i)]+' for input a' in log
            values=[v['computeMs'] for v in read(p/'times.json')];groups[label]+=values
            rounds.append(dict(id=name,label=label,mean_ms=statistics.mean(values),count=len(values)))
        means={k:statistics.mean(v) for k,v in groups.items()}
        ratios=[rounds[1]['mean_ms']/rounds[0]['mean_ms'],rounds[2]['mean_ms']/rounds[3]['mean_ms']]
        profiles={label:read(d/f'conv{i}_profile_{label}/profile.json')[1:] for label in groups}
        a=sum(x['averageMs'] for x in profiles['reference']);b=profiles['candidate']
        assert len(b)==2 and b[0]['name']==f'/model.{i}/WindowPackPlugin'
        cases.append(dict(index=i,means_ms=means,slowdown_percent=(means['candidate']/means['reference']-1)*100,
            paired_candidate_over_reference=ratios,rounds=rounds,profiles=profiles,
            profile_pack_ms=b[0]['averageMs'],profile_conv_ms=b[1]['averageMs'],profile_reference_ms=a,
            profile_break_even_pack_ms=a-b[1]['averageMs'],both_pairs_slower=all(x>1 for x in ratios)))
    assert all(c['both_pairs_slower'] for c in cases)
    result=dict(status='rejected_at_exploratory_screen',adopted=False,current_reference_unchanged=True,
        native_numerics=numerics,diagnostic_artifacts_verified=len(manifest),cases=cases,
        original18Conv_neighborhood_prepared_but_not_built=True,full_validation_run=False,formal_performance_run=False,
        limitations=['Two short pairs per shape, isolated target plus pack, not whole-model speed.','No formal temperature/power/RSS monitoring. GPU endpoint frequency 1020MHz; EMC endpoint samples vary for model3. Endpoints do not prove continuous clocks.','Separate Profile contains profiler overhead; never add it to formal C1 RAW.','Historical real activations plus generated inputs are diagnostic; not current full-val accuracy proof.','The rejected mapping does not establish that all lossless optimizations are exhausted.'])
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=review(a.study.resolve())
    with a.output.open('x') as f: json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(dict(status=result['status'],cases=[{k:v for k,v in c.items() if k in ['index','means_ms','slowdown_percent','profile_break_even_pack_ms']}for c in result['cases']])))
