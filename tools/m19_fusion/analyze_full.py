"""Review actual full-context implementation changes, RAW parity and precision gates."""
from pathlib import Path
import collections,hashlib,json,re,sys
import onnx

P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m19_20261031_v1';S=P/'outputs/modelopt_m613_20261031_v1'
sys.path.insert(0,str(R))
from native_scope_support import normalized
read=lambda f:json.loads(Path(f).read_text())
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
def write(f,x):
    assert not f.exists(),f
    f.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
full=R/'full_model';pull=R/'full_pull'
assert(pull/'QUALITY_EXPORTED.txt').is_file()and(full/'QUALITY_REVIEWED.txt').is_file()
gate=read(full/'quality_gate.json');q=gate['models']['m19_fused_l5']['enqueue']
old=read(R/'CURRENT_FULL_LAYERS.json')['Layers']
new=read(pull/'native_diagnostic/out.bin.layers.json')['Layers']
graph=onnx.load(R/'graphs/full_candidate_unqualified.onnx');onnx.checker.check_model(graph)
parent=onnx.load(S/'full_pull/graph/model.onnx')
oldnodes={v.name:v.SerializeToString()for v in parent.graph.node}
assert all(v.SerializeToString()==oldnodes[v.name]for v in graph.graph.node if v.name in oldnodes)
assert[v.SerializeToString()for v in parent.graph.initializer]==[v.SerializeToString()for v in graph.graph.initializer]
names={v.name for v in parent.graph.node if v.op_type=='Conv'}
def convmap(layers):
    result=collections.defaultdict(list)
    for v in layers:
        if v['LayerType']not in['CaskConvolution','CaskJitConv','CaskGemmConvolution']:continue
        for n in re.findall(r'\[ONNX Layer: ([^\]]+)\]',v.get('Metadata','')):
            if n in names:result[n].append(v)
    return result
a=convmap(old);b=convmap(new);scope=set(read(R/'PLAN.json')['Conv_nodes'])
changes=[];ambiguous=[];missing=[]
for n in sorted(names):
    if len(a[n])!=1 or len(b[n])!=1:
        (ambiguous if a[n]and b[n]else missing).append(dict(name=n,before_matches=len(a[n]),after_matches=len(b[n])));continue
    before=a[n][0];after=b[n][0]
    if normalized(before)!=normalized(after):
        changes.append(dict(name=n,in_original16Conv=n in scope,
            Tactic_changed=before.get('TacticName')!=after.get('TacticName')or before.get('TacticValue')!=after.get('TacticValue'),
            before=normalized(before),after=normalized(after)))
oldrun=read(S/'full_pull/quality/m613_fused_l5/full_context1/run.json')
newrun=read(pull/'quality/m19_fused_l5/full_context1/run.json')
assert len(oldrun['records'])==len(newrun['records'])==548
raw=[]
for before,after in zip(oldrun['records'],newrun['records']):
    assert before['image']==after['image']and before['image_sha256']==after['image_sha256']
    raw.append(dict(image=before['image'],raw_equal=before['raw_sha256']==after['raw_sha256'],metadata_equal=before['raw_metadata_sha256']==after['raw_metadata_sha256']))
assert all(x['metadata_equal']for x in raw)
summary=read(full/'quality_summary.json');budgets=summary['budgets']
result=dict(status='model19_full548_quality_and_context_inspector_reviewed_performance_pending',
    original_graph_weights_and_scales_byteexact=True,
    engines=read(full/'engine_manifest.json'),quality_rows=summary['rows'],quality_gate=gate,
    original_precision_gates_pass=q['quality_pass'],no_precision_gate_lowered=True,
    useful_MAC_budgets=budgets,inherited_phase2_zero_MACs_per_image=206438400,
    native_entry_counts_before=dict(collections.Counter(v['LayerType']for v in old)),
    native_entry_counts_after=dict(collections.Counter(v['LayerType']for v in new)),
    full_Cask_implementation_changes=changes,ambiguous_Cask_metadata=ambiguous,
    Conv_not_uniquely_mapped_to_Cask=missing,
    original16Conv_changed_count=sum(v['in_original16Conv']for v in changes),
    outside_original16Conv_changed_count=sum(not v['in_original16Conv']for v in changes),
    raw548_comparison=raw,raw548_bitexact_count=sum(v['raw_equal']for v in raw),
    metadata548_bitexact_count=sum(v['metadata_equal']for v in raw),
    full_model_performance_not_measured=True,candidate_adopted=False,
    limitations=['Full Builder5 may change implementations outside the graph edit;whole Engine/AP effects cannot be uniquely assigned to four Plugins.',
                'Actual context Inspector counts are not measured copy traffic or launch savings;NoOp is excluded from copying claims.',
                'Original full548 control evidence is reused by exact Engine/RAW/data identity;fresh control C1/C2 smoke and candidate548 run are separate.',
                'No new model19 NCU;reused static code identity and old dynamic data retain original scope.',
                'C1 model/launch 2x2 capacity comparison;C2 output parity only;four-route video/E2E/drop/stability remain untested.'])
write(R/'FULL_PREPARATION_ANALYSIS.json',result)
write(P/'docs/results/modelopt-model19-full-preparation-2026-10-31.json',result)
print(json.dumps(dict(status=result['status'],quality_rows=summary['rows'],raw548_bitexact=result['raw548_bitexact_count'],
    counts_before=result['native_entry_counts_before'],counts_after=result['native_entry_counts_after'],
    Cask_changes=len(changes),inside16=result['original16Conv_changed_count'],outside16=result['outside_original16Conv_changed_count'],
    ambiguous=len(ambiguous),non_Cask=len(missing),budgets=budgets),ensure_ascii=False))
