"""Render audited measured-window temperatures, board power and clock envelopes."""
import math

FIELDS = ('cpu_temperature_c', 'gpu_temperature_c', 'board_power_w',
          'cpu_mhz_min', 'cpu_mhz_max', 'gpu_mhz_min', 'gpu_mhz_max', 'emc_mhz')


def summarize_environment(rounds, group_key):
    observations = []
    for item in rounds:
        telemetry = item['telemetry']
        count = telemetry['selected_samples']
        if type(count) is not int or count <= 0:
            raise ValueError('Environment report requires actual measured-window telemetry samples')
        metrics = {key: dict(telemetry['metrics'][key]) for key in FIELDS}
        for key, values in metrics.items():
            inside = (values['mean'] >= values['minimum'] or math.isclose(values['mean'],values['minimum'],rel_tol=1e-12,abs_tol=1e-12)) \
                and (values['mean'] <= values['maximum'] or math.isclose(values['mean'],values['maximum'],rel_tol=1e-12,abs_tol=1e-12))
            if values['count'] != count or not all(math.isfinite(values[k]) for k in ('minimum', 'mean', 'maximum')) \
                    or not inside:
                raise ValueError(f'Invalid measured environment statistics: {item["id"]} {key}')
        observations.append(dict(id=item['id'],group=item[group_key],samples=count,
            power_mode=item['power_mode'],metrics=metrics))
    if not observations:
        raise ValueError('Environment report requires measured rounds')
    groups = {}
    for observation in observations:
        groups.setdefault(observation['group'], []).append(observation)
    combined = {}
    for label, entries in groups.items():
        if any(e['power_mode'] != entries[0]['power_mode'] for e in entries):
            raise ValueError(f'Power mode changed within {label}')
        count = sum(e['samples'] for e in entries)
        combined[label] = dict(samples=count,power_mode=entries[0]['power_mode'],metrics={
            key:dict(count=count,minimum=min(e['metrics'][key]['minimum'] for e in entries),
                mean=math.fsum(e['metrics'][key]['mean']*e['samples'] for e in entries)/count,
                maximum=max(e['metrics'][key]['maximum'] for e in entries)) for key in FIELDS})
    return dict(groups=combined,rounds=observations,
        sampling_intervals_ms=sorted({r['telemetry']['interval_ms'] for r in rounds}),
        timestamp_resolution_seconds=sorted({r['telemetry']['timestamp_resolution_seconds'] for r in rounds}),
        scope='Audited samples overlapping formal measured loops; timestamp boundary uncertainty <= 1 second',
        aggregation='Means weighted by telemetry sample count; ranges span all selected samples',
        power_scope='Observed board input power; power mode is a separate setting, not measured watts',
        clock_scope='Observed active CPU/GPU clock envelopes and EMC frequency; no frequency-lock or no-throttling claim',
        utilization_and_memory='CPU/GPU utilization and RAM usage were not aggregated by this analyzer')


def environment_markdown(environment, labels=None):
    labels = labels or {}
    def label(value):return labels.get(value,value)
    def triple(value):return f'{value["minimum"]:.3f} / {value["mean"]:.3f} / {value["maximum"]:.3f}'
    def clocks(metrics,low,high=None):
        return f'{metrics[low]["minimum"]:.0f}–{metrics[high or low]["maximum"]:.0f}'
    def mode(value):return f'{value["name"]} (id {value["id"]})'
    lines=['','## Temperature, actual board power and observed frequencies','',
        environment['scope']+'. '+environment['aggregation']+'.',
        f'Sampling interval (ms): {environment["sampling_intervals_ms"]}; timestamp resolution (s): {environment["timestamp_resolution_seconds"]}.','']
    for title,entries in [('Per stage/precision',[(label(k),v) for k,v in environment['groups'].items()]),
                           ('Per measured round',[(r['id'],r) for r in environment['rounds']])]:
        lines += [f'### {title}','',
            '| Stage / round | CPU °C min/mean/max | GPU °C min/mean/max | Board W min/mean/max | Samples |',
            '|---|---:|---:|---:|---:|']
        for name,value in entries:
            m=value['metrics']
            lines.append(f'| {name} | {triple(m["cpu_temperature_c"])} | {triple(m["gpu_temperature_c"])} | {triple(m["board_power_w"])} | {value["samples"]} |')
        lines += ['','| Stage / round | Active CPU MHz envelope | GPU MHz envelope | EMC MHz | Power mode |',
            '|---|---:|---:|---:|---|']
        for name,value in entries:
            m=value['metrics']
            lines.append(f'| {name} | {clocks(m,"cpu_mhz_min","cpu_mhz_max")} | {clocks(m,"gpu_mhz_min","gpu_mhz_max")} | {clocks(m,"emc_mhz")} | {mode(value["power_mode"])} |')
        lines.append('')
    lines += [environment['power_scope']+'.',environment['clock_scope']+'.',environment['utilization_and_memory']+'.']
    return lines
