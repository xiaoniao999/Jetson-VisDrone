"""Bind a same-Engine CUDA Graph study to the accepted model613 reference."""
from pathlib import Path
import json,hashlib,shutil
P=Path(__file__).resolve().parents[2];OLD=P/'outputs/modelopt_m613_20261031_v1';R=P/'outputs/modelopt_graph613_20261031_v1'
read=lambda f:json.loads(f.read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
selected=read(OLD/'SELECTED_RESEARCH_REFERENCE.json')
assert selected['engine_sha256']=='7c6edf3786dacad27402592ec9133e30692545d2323aa9c3ff318c46e0a3fc8f'
R.mkdir(exist_ok=False)
for name in ['runner_identity.json','runtime_extensions.json','board_property_probe.json','input4.bin']:
    shutil.copy2(OLD/'full_model'/name,R/name)
shutil.copy2(OLD/'full_pull/quality/m613_fused_l5/full_context1/run.json',R/'reference_full_run.json')
shutil.copy2(OLD/'full_model/quality_gate.json',R/'reference_quality_gate.json')
for f in Path(__file__).parent.glob('*.py'):shutil.copy2(f,R/f.name)
plan=dict(scope='same_m613_engine_launch_enqueue_vs_graph_C1',engine=selected['engine'],
    engine_unchanged=True,graph_unchanged=True,precision_unchanged=True,
    quality='All548 graph C1 outputs and metadata must match accepted enqueue;8 graph C2 smoke images.',
    screen_order=['enqueue','graph','graph','enqueue'],screen_contexts=1,screen_formal_adoption=False,
    parent_result_sha256=sha(OLD/'RESULT_FROZEN.json'),
    method_reference='https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/optimization.html',
    method='Fixed addresses, one captured graph per context; initial enqueue flush; reject empty/failed capture; no fallback.',
    core_source_sha256=read(R/'runner_identity.json')['source_sha256'])
(R/'PLAN.json').write_text(json.dumps(plan,indent=2))
ready={f.name:sha(f)for f in R.iterdir()if f.is_file()}
(R/'READY.json').write_text(json.dumps(ready,indent=2))
print('Prepared same-Engine quality and bounded launch-mode screen',len(ready),'inputs')
