from pathlib import Path
import hashlib
import json
import sys

root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'tools'))
from check_project_docs import check

def load(name):return json.loads((root/name).read_text())
performance=(root/'docs/performance-optimization.md').read_text()
quality=(root/'docs/accuracy-validation.md').read_text()
model_text=(root/'docs/model-analysis.md').read_text()

def section(title):return performance.split('## '+title+'\n',1)[1].split('\n## ',1)[0]
def row(cells):return '| '+' | '.join(cells)+' |'
checked=0
cases=[('CUDA 预处理与首轮 FP32 验证（2026-10-18）',load('docs/results/jetson-fp32-2026-10-18.json')['backends']),
       ('Python → C++ → CUDA 三阶段（2026-10-19）',load('docs/results/optimization-benchmark-2026-10-19.json')['stages']),
       ('加入 mixed FP16 的同批次四阶段（2026-10-19）',load('docs/results/optimization-four-stage-2026-10-19.json')['stages'])]
for title,stages in cases:
 text=section(title)
 for name,value in stages.items():
  m=value.get('request',value.get('metrics',{}).get('request_ms'))
  expected=[f'{m[k]:.3f}' for k in ('mean_ms','p50_ms','p95_ms')]+[f'{value["throughput_requests_per_second"]:.3f}']
  assert any(all(f'| {token} |' in line for token in expected) for line in text.splitlines() if line.startswith('| ')),(title,name,expected)
  checked+=4

four=load('docs/results/optimization-four-stage-2026-10-19.json')
abc=load('docs/results/optimization-benchmark-2026-10-19.json')
initial=load('docs/results/performance-history-2026-10-21.json')
for title,groups,rounds in [
 (cases[0][0],initial['groups'],[(r['id'],r['telemetry']) for r in initial['rounds']]),
 (cases[1][0],abc['thermal_power_frequency']['stages'],[(r['id'],r) for r in abc['thermal_power_frequency']['rounds']]),
 (cases[2][0],four['measured_environment']['groups'],[(r['id'],r) for r in four['measured_environment']['rounds']])]:
 text=section(title)
 for label,entry in [*groups.items(),*rounds]:
  m=entry['metrics']
  expected=[label]
  for key in ['cpu_temperature_c','gpu_temperature_c','board_power_w']:
   expected.append(' / '.join(f'{m[key][k]:.3f}' for k in ['minimum','mean','maximum']))
  expected.append(str(entry.get('samples',entry.get('selected_samples'))))
  assert row(expected) in text,(title,label)
  checked+=10
  frequencies=[label,f'{m["cpu_mhz_min"]["minimum"]:.0f}–{m["cpu_mhz_max"]["maximum"]:.0f}',
   f'{m["gpu_mhz_min"]["minimum"]:.0f}–{m["gpu_mhz_max"]["maximum"]:.0f}',
   f'{m["emc_mhz"]["minimum"]:.0f}–{m["emc_mhz"]["maximum"]:.0f}','25W（id 1）']
  assert row(frequencies) in text,(title,label,'frequency')
  checked+=6

fp16=load('docs/results/fp16-baseline-2026-10-21.json')
for key,label in [('decode_ms','读图/解码'),('prepare_ms','主机输入准备'),('upload_ms','图像 H2D（event）'),('kernel_ms','预处理 kernel（event）'),
 ('input_stage_ms','GPU 输入阶段（含上传/kernel）'),('inference_ms','TRT enqueue 事件区间'),('d2h_ms','D2H（event）'),
 ('transfer_inference_ms','主机传输/执行/等待合计'),('postprocess_ms','CPU 后处理含 NMS'),('request_ms','完整请求')]:
 expected=[label,*[f'{fp16["metrics"][key][k]:.6f}' for k in ['mean_ms','p50_ms','p95_ms']]]
 assert row(expected) in performance,key
 checked+=3
for key,label in [('cpu_temperature_c','CPU °C'),('gpu_temperature_c','GPU °C'),('board_power_w','板级输入 W'),
 ('cpu_util_percent','系统 CPU %（列出核心平均）'),('gpu_util_percent','GPU %'),('emc_util_percent','EMC %'),
 ('ram_used_mb','系统共享 RAM 已用 MB'),('ram_total_mb','系统 RAM 总量 MB')]:
 expected=[label,*[f'{fp16["resource_metrics"][key][k]:.3f}' for k in ['minimum','mean','maximum']]]
 assert row(expected) in performance,key
 checked+=3
model=load('docs/results/model-structure-2026-10-21.json')
for layer in model['layers']:
 expected=[str(layer['index']),layer['type'],str(layer['from_layers']),f'{layer["inference_parameters"]:,}',f'{layer["inference_flops"]/1e9:.6f}']
 assert ('| '+' | '.join(expected)+' |') in model_text,layer['index']
 checked+=2
fp16_quality=load('docs/results/tensorrt-fp16-quality-2026-10-19.json')
for name,entry in fp16_quality['splits'].items():
 for key in ['AP','AP50','AP75']:
  assert f'{entry["reference"][key]*100:.6f}' in quality,(name,key,'reference')
  assert f'{entry["candidate"][key]*100:.6f}' in quality,(name,key,'candidate')
  checked+=2
protected=json.loads((root/'docs/archive/2026-10-21/protected-source-and-data.json').read_text())
unchanged=0
for name,digest in protected.items():
 if name=='THIRD_PARTY.md':continue
 assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,('Protected source/data changed',name)
 unchanged+=1
old=(root/'docs/archive/2026-10-21/THIRD_PARTY.md').read_text()
expected=old.replace('](docs/model-and-data.md)','](docs/model-analysis.md)').replace('`docs/quality-evaluation.md`','[精度验证](docs/accuracy-validation.md)')
assert (root/'THIRD_PARTY.md').read_text()==expected,'Third-party text changed beyond document references'
report=check(root)
assert report['status']=='pass',report['errors']
report.update(data_values_checked_against_result_json=checked,original_source_and_result_files_unchanged=unchanged,
              third_party_change='only two document references updated; original bytes archived',
              measurement='No inference, profiling, model conversion or package installation performed')
archive=root/'docs/archive/2026-10-21'
mapping={
 'README.md':['README.md'],'docs/README.md':['README.md'],'docs/development.md':['docs/development.md'],
 'docs/fp16-model-analysis.md':['docs/model-analysis.md','docs/performance-optimization.md'],
 'docs/jetson-gpu-python.md':['docs/development.md','docs/performance-optimization.md','docs/accuracy-validation.md'],
 'docs/model-and-data.md':['docs/model-analysis.md'],
 'docs/optimization-benchmark.md':['docs/performance-optimization.md'],
 'docs/quality-evaluation.md':['docs/accuracy-validation.md'],
 'docs/runtime-design.md':['docs/performance-optimization.md'],
 'docs/technical-roadmap.md':['README.md','docs/performance-optimization.md','docs/accuracy-validation.md'],
 'docs/tensorrt-fp16.md':['docs/development.md','docs/performance-optimization.md','docs/accuracy-validation.md'],
 'docs/tensorrt-quality.md':['docs/development.md','docs/accuracy-validation.md'],
 'docs/validation.md':['docs/performance-optimization.md','docs/accuracy-validation.md'],
 'docs/results/fp16-baseline-2026-10-21.md':['docs/performance-optimization.md'],
 'docs/results/model-structure-2026-10-21.md':['docs/model-analysis.md'],
 'docs/results/optimization-benchmark-2026-10-19.md':['docs/performance-optimization.md'],
 'docs/results/optimization-four-stage-2026-10-19.md':['docs/performance-optimization.md'],
 'docs/results/tensorrt-fp16-quality-2026-10-19.md':['docs/accuracy-validation.md'],
 'docs/results/tensorrt-fp32-quality-2026-10-19.md':['docs/accuracy-validation.md']}
assert len(mapping)==19
result=dict(date='2026-10-21',original_markdown_documents=20,primary_markdown_documents=5,
 archived_project_markdown_documents=19,third_party_license_retained=True,
 policy='Five primary documents; append experiments to topic documents; original outputs/models and existing result JSON/SVG unchanged',
 migration=mapping,validation=report)
(archive/'reorganization.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False,indent=2))
