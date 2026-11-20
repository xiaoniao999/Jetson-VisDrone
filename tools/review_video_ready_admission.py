#!/usr/bin/env python3
"""Audit sample-ready admission without hiding dropped candidates behind P99.

All source/slot/tick/batch checks are inherited from review_video_nvmm. New
decision timestamps are joined to the actual inference and sampler records;
host submission gaps are not mislabeled as measured CUDA-device idle time.
"""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import statistics

from review_video_latency import STAGES, distribution as base_distribution
from review_video_nvmm import read_json, review_run
from review_video_uvc_stability import csv_records, require


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / 'outputs/video_admission_20261113_v1'
RUN_NAMES = ('baseline_a', 'ready_a', 'ready_b', 'baseline_b')
POLICIES = ('sample-aware', 'sample-ready')
ADMISSION_FIELDS = (
    'inference_start_ns', 'predicted_finish_ns', 'estimated_prepare_ns',
    'sampler_jitter_ns', 'guard_ns', 'wait_limit_ns', 'observed_sample_ns',
    'observed_mask', 'wait_outcome',
)
OUTCOMES = {
    'idle', 'baseline_only', 'guard_rejected', 'tick_out_of_range', 'no_fit',
    'already_sampled', 'sampled', 'sampled_empty', 'timeout',
    'inference_finished', 'cancelled', 'sampling_finished',
}


def delta_ms(row, begin, end):
    return (int(row[end]) - int(row[begin])) / 1e6


def distribution(values):
    # Lower margins and negative prediction errors matter to this experiment;
    # keep minima in addition to the established latency distribution fields.
    result = base_distribution(values)
    if result is not None:
        result['min'] = min(values)
    return result


def cohort(frames):
    """Stage means telescope on this one cohort; stage P99s do not."""
    if not frames:
        return dict(count=0)
    stages = {name: distribution([delta_ms(row, begin, end) for row in frames])
              for name, begin, end in STAGES}
    return dict(
        count=len(frames),
        age_ms=distribution([delta_ms(row, 'scheduled_release_ns', 'result_available_ns')
                             for row in frames]),
        candidate_wait_ms=stages['sample_to_batch'], stage_ms=stages,
        stage_mean_sum_ms=sum(value['mean'] for value in stages.values()),
        sampling_phase_counts=dict(Counter(int(row['sampling_tick']) % 5 for row in frames)),
        selected_source_age_ms=distribution([delta_ms(row, 'scheduled_release_ns', 'sampled_ns')
                                             for row in frames]))


def slowest(frames):
    return sorted(frames, key=lambda row: delta_ms(row, 'scheduled_release_ns', 'result_available_ns'))[
        -max(1, math.ceil(len(frames) * .01)):]


def decision_summary(records):
    attempted = [row for row in records if row['target_ns']]
    observed = [row for row in attempted if row['observed']]
    new_window = [row for row in attempted if row['target_beyond_original_lookahead']]
    matched = [row for row in records if row['predicted_batch_id'] is not None]
    return dict(
        batches=len(records), outcome_counts=dict(Counter(row['outcome'] for row in records)),
        attempted_batches=len(attempted), observed_tick_batches=len(observed),
        observed_nonempty_tick_batches=sum(row['observed_mask'] != 0 for row in observed),
        observed_empty_tick_batches=sum(row['observed_mask'] == 0 for row in observed),
        attempts_beyond_original_lookahead=len(new_window),
        observed_beyond_original_lookahead=sum(row['observed'] for row in new_window),
        admitted_updated_slots_beyond_original_lookahead=sum(row['updated_slots'] for row in new_window),
        new_window_actual_ready_margin_ms=distribution([row['actual_ready_margin_ms'] for row in new_window
                                                       if row['predicted_batch_id'] is not None]),
        batches_admitting_target_or_later_tick=sum(row['updated_slots'] > 0 for row in attempted),
        observed_updated_slots_checked=sum(row['checked_slots'] for row in observed),
        admitted_updated_slots=sum(row['updated_slots'] for row in attempted),
        timeout_batches=sum(row['outcome'] == 'timeout' for row in attempted),
        deadline_elapsed_before_wait_batches=sum(row['outcome'] == 'timeout' and not row['target_ns']
                                                 for row in records),
        inference_finished_during_wait_batches=sum(row['outcome'] == 'inference_finished' for row in attempted),
        inference_finished_before_extra_wait_batches=sum(row['outcome'] == 'inference_finished' and
                                                         not row['target_ns'] for row in records),
        extra_wait_ms=distribution([row['extra_wait_ms'] for row in attempted]),
        guard_ms=distribution([row['guard_ms'] for row in matched]),
        sampler_jitter_budget_ms=distribution([row['sampler_jitter_ms'] for row in matched]),
        attempted_fit_slack_ms=distribution([row['fit_slack_ms'] for row in attempted]),
        wait_exit_relative_to_limit_ms=distribution([row['wait_exit_relative_to_limit_ms'] for row in attempted]),
        wait_exit_after_limit_batches=sum(row['wait_exit_relative_to_limit_ms'] > 0 for row in attempted),
        observed_sample_relative_to_limit_ms=distribution([row['observed_sample_relative_to_limit_ms']
                                                           for row in observed]),
        observed_sample_after_limit_batches=sum(row['observed_sample_relative_to_limit_ms'] > 0
                                                for row in observed),
        predicted_inference_error_ms=distribution([row['predicted_inference_error_ms'] for row in matched]),
        preparation_prediction_error_ms=distribution([row['preparation_prediction_error_ms'] for row in matched]),
        actual_ready_margin_ms=distribution([row['actual_ready_margin_ms'] for row in matched]),
        attempted_actual_ready_margin_ms=distribution([row['actual_ready_margin_ms'] for row in attempted
                                                       if row['predicted_batch_id'] is not None]),
        negative_actual_ready_margin_batches=sum(row['actual_ready_margin_ms'] < 0 for row in matched),
        sign_convention='Positive actual_ready_margin_ms means preparation finished before the predicted batch actually completed.',
        new_attempt_scope='Targets beyond the original sample-aware lookahead ceiling under this decision snapshot; not a replay of the other run.')


def audit_admission(run, case, batches, source):
    samples = csv_records(run / 'result/sampling.csv')
    by_schedule = {int(row['scheduled_ns']): row for row in samples}
    schedule = sorted(by_schedule)
    by_actual = {int(row['actual_ns']): row for row in samples}
    require(len(by_actual) == len(samples), 'Sampler completion timestamps are not unique')
    inferred = {int(row['inference_submit_ns']): row for row in batches
                if int(row['submitted_mask'])}
    source_by_batch = defaultdict(list)
    for frame in source:
        if int(frame['batch_id']) >= 0:
            source_by_batch[int(frame['batch_id'])].append(frame)
    records = []
    original_budget = min(4_000_000, max(0, case['prepare_margin_ms'] * 1_000_000 - 2_000_000))

    for batch in batches:
        require(all('admission_' + field in batch for field in ADMISSION_FIELDS),
                'Missing AdmissionDecision columns; an older binary cannot audit sample-ready')
        decision = {field: (batch['admission_' + field] if field == 'wait_outcome'
                            else int(batch['admission_' + field])) for field in ADMISSION_FIELDS}
        outcome = decision['wait_outcome']
        require(outcome in OUTCOMES, f'Unknown admission outcome: {outcome}')
        batch_id = int(batch['batch_id'])
        target = int(batch['align_sample_target_ns'])
        observed = bool(int(batch['align_sample_observed']))
        require(not observed or target, 'Observed admission has no target tick')
        target_sample = by_schedule.get(target)
        require(not target or target_sample is not None, 'Admission target is outside the sampler ledger')
        next_index = bisect_right(schedule, int(batch['pace_deadline_ns']))
        next_tick = schedule[next_index] if next_index < len(schedule) else None
        observed_sample = None
        if decision['observed_sample_ns']:
            observed_sample = by_actual.get(decision['observed_sample_ns'])
            require(observed_sample is not None, 'Observed sampler completion has no exact CSV match')
            require(decision['observed_sample_ns'] <= int(batch['pace_end_ns']),
                    'Admission snapshot contains a sampler completion from after admission returned')
            require(int(observed_sample['selected_mask']) == decision['observed_mask'],
                    'Admission observed mask differs from its sampler completion')
            # already_sampled is a snapshot, not a wait attempt: its legacy
            # target output remains zero. Recover the next scheduled tick from
            # the logged deadline instead of inventing an attempted wait.
            observed_target = target or (next_tick if outcome == 'already_sampled' else None)
            require(observed_target is not None and
                    int(observed_sample['scheduled_ns']) >= observed_target,
                    'Admission observed a sampler completion older than its target')
        require(not observed or observed_sample is not None,
                'Observed target has no actual sampler completion snapshot')
        if case['prepare_policy'] == 'sample-ready':
            require((outcome in ('sampled', 'sampled_empty')) == observed,
                    'Sample-ready outcome and observed flag disagree')
            if target:
                require(target + decision['sampler_jitter_ns'] <= decision['wait_limit_ns'],
                        'Sample-ready attempted a tick outside its recorded fit condition')

        admitted = source_by_batch[batch_id]
        initial_mask = sum(1 << int(frame['slot']) for frame in admitted)
        require(initial_mask == int(batch['initial_mask']), 'Admitted source rows differ from initial batch mask')
        updated = checked = 0
        if target_sample:
            tick = int(target_sample['tick'])
            updated = sum(int(frame['sampling_tick']) >= tick for frame in admitted)
            if observed:
                selected_mask = int(target_sample['selected_mask'])
                for frame in admitted:
                    if selected_mask & (1 << int(frame['slot'])):
                        checked += 1
                        require(int(frame['sampling_tick']) >= tick,
                                'Observed target tick but admitted its replaced older candidate')

        predicted = None
        if decision['inference_start_ns']:
            predicted = inferred.get(decision['inference_start_ns'])
            require(predicted is not None, 'Predicted inference start has no exact batch submission match')
            require(int(predicted['batch_id']) < batch_id, 'Admission predicts its own/future batch')
            if case['prepare_policy'] == 'sample-ready':
                require(decision['wait_limit_ns'] == decision['predicted_finish_ns'] -
                        decision['estimated_prepare_ns'] - decision['guard_ns'],
                        'Sample-ready limit does not equal predicted finish minus preparation and guard')

        record = dict(
            batch_id=batch_id, outcome=outcome, target_ns=target,
            target_tick=int(target_sample['tick']) if target_sample else None,
            observed=observed, observed_mask=decision['observed_mask'],
            observed_tick=int(observed_sample['tick']) if observed_sample else None,
            target_beyond_original_lookahead=bool(target and target >
                int(batch['pace_deadline_ns']) + original_budget - 1_000_000),
            checked_slots=checked, updated_slots=updated,
            extra_wait_ms=max(0, int(batch['pace_end_ns']) -
                              max(int(batch['pace_begin_ns']), int(batch['pace_deadline_ns']))) / 1e6,
            predicted_batch_id=int(predicted['batch_id']) if predicted else None,
            guard_ms=decision['guard_ns'] / 1e6,
            sampler_jitter_ms=decision['sampler_jitter_ns'] / 1e6,
            fit_slack_ms=(decision['wait_limit_ns'] - target - decision['sampler_jitter_ns']) / 1e6
                         if target else None,
            # wait_for is not a hard realtime primitive. A notification and
            # timeout may race; report observed overshoot instead of rejecting
            # a valid decision merely because the scheduler woke it late.
            wait_exit_relative_to_limit_ms=(int(batch['pace_end_ns']) - decision['wait_limit_ns']) / 1e6
                                            if target else None,
            observed_sample_relative_to_limit_ms=(decision['observed_sample_ns'] -
                                                  decision['wait_limit_ns']) / 1e6
                                                 if decision['observed_sample_ns'] else None,
            predicted_inference_error_ms=(int(predicted['inference_complete_ns']) -
                                          decision['predicted_finish_ns']) / 1e6 if predicted else None,
            preparation_prediction_error_ms=delta_ms(batch, 'batch_selected_ns', 'cpu_prepare_end_ns') -
                                            decision['estimated_prepare_ns'] / 1e6 if predicted else None,
            actual_ready_margin_ms=(int(predicted['inference_complete_ns']) -
                                    int(batch['cpu_prepare_end_ns'])) / 1e6 if predicted else None,
            decision=decision)
        records.append(record)
    return records


def review_case(run):
    # This call retains the complete V020 source, fixed-grid, mask, identity and
    # device-buffer association audit. New statistics do not replace that audit.
    case, frames = review_run(run)
    require(case['video_path'] == 'nvmm', 'Admission comparison requires NVMM on every run')
    require(case['prepare_policy'] in POLICIES, 'Unexpected preparation policy')
    launch = read_json(run / 'launch.json')
    require(launch['prepare_policy'] == case['prepare_policy'], 'Launch and summary policy disagree')
    require(case['detection_hz_per_stream'] == 15, 'Admission comparison requires fixed 15 Hz sampling')
    batches = csv_records(run / 'result/batches.csv')
    source = csv_records(run / 'result/source_frames.csv')
    decisions = audit_admission(run, case, batches, source)
    inferred = [row for row in batches if int(row['submitted_mask'])]
    gaps = [delta_ms({'begin': a['inference_complete_ns'], 'end': b['inference_submit_ns']},
                     'begin', 'end') for a, b in zip(inferred, inferred[1:])]
    starvation = [max(0, (int(b['cpu_prepare_end_ns']) - int(a['inference_complete_ns'])) / 1e6)
                  for a, b in zip(inferred, inferred[1:])]
    case.update(admission_audit=dict(passed=True, **decision_summary(decisions)),
                admission_decisions=decisions, own_slowest_one_percent=cohort(slowest(frames)),
                delivered_candidate_wait_ms=cohort(frames)['candidate_wait_ms'],
                inference_submission_gap=dict(ms=distribution(gaps), total_ms=sum(gaps),
                    total_ms_per_input_second=sum(gaps) / case['seconds'],
                    preparation_late_to_previous_completion_ms=distribution(starvation),
                    preparation_late_batches=sum(value > 0 for value in starvation),
                    note='Host interval from previous inference completion to next submission; pack/VIC may still run, so this is not measured whole-GPU idle.'))
    case['capacity_and_phase'] = capacity_and_phase(run, case, frames, inferred, decisions)
    end = read_json(run / 'result/summary.json')['input_window_end_raw_ns']
    fresh_in_window = sum(not int(frame['late_result']) and int(frame['result_available_ns']) < end
                          for frame in frames)
    case['fps_counting_scope'] = dict(
        fresh_results_before_input_end=fresh_in_window,
        fresh_results_after_input_end=case['counters']['fresh'] - fresh_in_window,
        fresh_results_including_drain=case['counters']['fresh'],
        note='FPS excludes post-input drain; age distributions and loss accounting use the complete retained ledger.')
    case['recorded_clock_evidence'] = recorded_clocks(run)
    return dict(case=case, frames=frames, source=source, batches=batches,
                decisions=decisions, gaps=gaps, starvation=starvation)


def capacity_and_phase(run, case, frames, batches, decisions):
    start = int((run / 'result/start_raw_ns.txt').read_text())
    hz = case['detection_hz_per_stream']
    period = 1000 / hz
    frame_by_batch = defaultdict(list)
    for frame in frames:
        frame_by_batch[int(frame['batch_id'])].append(frame)
    decision_by_batch = {row['batch_id']: row for row in decisions}

    def observation(rows):
        durations = [delta_ms(row, 'inference_submit_ns', 'inference_complete_ns') for row in rows]
        selected = [frame for row in rows for frame in frame_by_batch[int(row['batch_id'])]]
        waits = [delta_ms(frame, 'sampled_ns', 'batch_selected_ns') for frame in selected]
        admission = [decision_by_batch[int(row['batch_id'])] for row in rows]
        return dict(
            inferred_batches=len(rows), inference_call_ms=distribution(durations),
            inference_longer_than_sampling_period_count=sum(value > period for value in durations),
            inference_longer_than_sampling_period_percent=100 * sum(value > period for value in durations) /
                len(durations) if durations else None,
            candidate_wait_ms=distribution(waits), candidate_wait_below_1ms_frames=sum(value < 1 for value in waits),
            observed_alignment_batches=sum(row['observed'] for row in admission),
            negative_actual_ready_margin_batches=sum(row['actual_ready_margin_ms'] is not None and
                                                     row['actual_ready_margin_ms'] < 0 for row in admission))

    intervals = [(int(b['inference_submit_ns']) - int(a['inference_submit_ns'])) / 1e6
                 for a, b in zip(batches, batches[1:])]
    # Ten-second windows expose crossing the fixed sampling period. Otherwise,
    # a faster early baseline can look like a policy-induced queue improvement.
    windows = []
    for offset in range(0, case['seconds'], 10):
        end = min(case['seconds'], offset + 10)
        rows = [row for row in batches if start + offset * 1_000_000_000 <=
                int(row['inference_submit_ns']) < start + end * 1_000_000_000]
        windows.append(dict(begin_input_second=offset, end_input_second=end, **observation(rows)))
    by_source_phase = {
        str(phase): cohort([row for row in frames if int(row['sampling_tick']) % 5 == phase])
        for phase in range(5)}
    # The rational calculation keeps the same origin and frequency as the
    # sampler. These are phases on the 15 Hz grid, not source-frame identities.
    grid_phase = {
        field: distribution([((int(row[field]) - start) * hz % 1_000_000_000) / hz / 1e6
                             for row in batches])
        for field in ('batch_selected_ns', 'inference_submit_ns')}
    edges = [0, 1, 5, 10, 20, 30, 40, 50, 60, period, float('inf')]
    waits = [delta_ms(row, 'sampled_ns', 'batch_selected_ns') for row in frames]
    histogram = [dict(begin_ms=lo, end_ms=hi if math.isfinite(hi) else None,
                      count=sum(lo <= value < hi for value in waits))
                 for lo, hi in zip(edges, edges[1:])]
    return dict(
        sampling_period_ms=period, all_submitted=observation(batches),
        submit_interval_ms=distribution(intervals),
        submit_interval_longer_than_sampling_period_percent=100 * sum(value > period for value in intervals) /
            len(intervals) if intervals else None,
        candidate_wait_histogram_ms=histogram, grid_phase_ms=grid_phase,
        by_sampling_tick_modulo_5=by_source_phase, ten_second_windows=windows,
        scope='Overall includes drained submissions; ten-second windows use submission time within the input window. Tick modulo 5 is the 24/15 source-sampling phase.',
        interpretation='When inference plus inter-call overhead becomes faster than the sampling period, an empty candidate mailbox may wait for a new tick. A negative ready margin then need not be caused by lookahead. These logs do not isolate a thermal or policy cause.')


def recorded_clocks(run):
    lines = (run / 'tegrastats.log').read_text().splitlines()
    gpu_tokens = [match.group(1) for line in lines
                  if (match := re.search(r'\bGR3D_FREQ\s+(\S+)', line))]
    cpu_mhz = [int(value) for line in lines
               for block in re.findall(r'\bCPU\s+\[([^]]+)\]', line)
               for value in re.findall(r'@(\d+)', block)]
    frequency_tokens = [token for token in gpu_tokens if '@' in token]
    return dict(
        source=str(run / 'tegrastats.log'), lines=len(lines),
        gpu_field_token_counts=dict(Counter(gpu_tokens)),
        gpu_frequency_value_samples=len(frequency_tokens), gpu_frequency_tokens=sorted(set(frequency_tokens)),
        cpu_frequency_mhz_values=sorted(set(cpu_mhz)), cpu_frequency_value_samples=len(cpu_mhz),
        emc_frequency_field_lines=sum('EMC_FREQ' in line for line in lines),
        note='GR3D_FREQ entries containing only utilization percent do not record GPU MHz. Rising temperature and service time alone do not establish thermal throttling. Whole retained telemetry includes startup and drain.')


def capacity_evidence(cases, comparison, groups):
    by_name = {case['name']: case for case in cases}
    paired_changes = []
    for baseline, candidate in (('baseline_a', 'ready_a'), ('baseline_b', 'ready_b')):
        if baseline not in by_name or candidate not in by_name:
            continue
        a, b = by_name[baseline], by_name[candidate]
        paired_changes.append(dict(baseline=baseline, candidate=candidate,
            p99_change_ms=b['age_ms']['p99'] - a['age_ms']['p99'],
            mean_age_change_ms=b['age_ms']['mean'] - a['age_ms']['mean'],
            fps_change=b['fresh_input_window_fps'] - a['fresh_input_window_fps'],
            overload_change=b['counters']['overload'] - a['counters']['overload']))
    complete = len(paired_changes) == 2 and comparison is not None
    consistent = all(row['p99_change_ms'] < 0 for row in paired_changes) if complete else None
    losses_not_increased = comparison['candidate_loss_change_percentage_points'] <= 0 if complete else None
    gap_not_increased = comparison['submission_gap_change_ms_per_input_second'] <= 0 if complete else None
    return dict(
        source='Original local ABBA CSV and tegrastats only; no additional board run.',
        acceptance_rule='Require consistent P99 direction without evident extra GPU idle/drop tradeoff before changing recommendation; disclose run variation.',
        paired_changes=paired_changes, consistent_p99_improvement=consistent,
        pooled_loss_rate_did_not_increase=losses_not_increased,
        pooled_host_submission_gap_did_not_increase=gap_not_increased,
        adoption_supported=bool(consistent and losses_not_increased and gap_not_increased) if complete else None,
        pooled_comparison=comparison,
        per_run={case['name']: dict(
            fps=case['fresh_input_window_fps'], age_ms=case['age_ms'],
            counting_scope=case['fps_counting_scope'], counters=case['counters'],
            admission=case['admission_audit'], submission_gap=case['inference_submission_gap'],
            capacity_and_phase=case['capacity_and_phase'],
            gpu_temperature_c=case['gpu_temperature_c'], clocks=case['recorded_clock_evidence']) for case in cases},
        interpretation=[
            'The 15 Hz sampling period is 66.667 ms. Compare service durations and their time windows before attributing queue changes to admission policy.',
            'A faster service regime can exhaust the pending candidate and wait for the next fixed tick. Then candidate wait shrinks while readiness may occur after prior inference completion.',
            'Observed GPU temperature and inference duration changed with run order; the recorded utilization-only GPU fields cannot confirm GPU clock reduction or thermal throttling.',
            'An aggregate submission-gap reduction is not an isolated policy effect when baseline runs occupy different service/phase regimes.',
            'Fresh FPS excludes drain; complete-source accounting and pooled delivered-frame P99 retain drain. Do not substitute fresh including drain / duration as FPS.'])


def aggregate_group(items):
    cases = [item['case'] for item in items]
    frames = [frame for item in items for frame in item['frames']]
    decisions = [row for item in items for row in item['decisions']]
    seconds = sum(row['seconds'] for row in cases)
    counts = {key: sum(row['counters'][key] for row in cases) for key in cases[0]['counters']}
    cpu, pss = {}, {}
    for process in ('detector', 'sender'):
        work = sum(row['cpu'][process]['cpu_total_seconds'] for row in cases)
        elapsed = sum(row['cpu'][process]['observed_wall_seconds'] for row in cases)
        cpu[process] = dict(equivalent_cores=work / elapsed, cpu_seconds=work, observed_wall_seconds=elapsed)
        values = [row['page_table_memory_after_first_10s'][process]['pss_mib'] for row in cases]
        pss[process] = dict(pooled_sample_mean_mib=sum(v['mean'] * v['count'] for v in values) /
                           sum(v['count'] for v in values),
                           mean_of_run_medians_mib=statistics.mean(v['p50'] for v in values))
    gaps = [value for item in items for value in item['gaps']]
    starvation = [value for item in items for value in item['starvation']]
    delivered = cohort(frames)
    return dict(
        runs=[row['name'] for row in cases], run_count=len(cases), total_input_seconds=seconds,
        fps=sum(row['fresh_input_window_fps'] * row['seconds'] for row in cases) / seconds,
        mean_run_fps=statistics.mean(row['fresh_input_window_fps'] for row in cases),
        run_fps=[row['fresh_input_window_fps'] for row in cases],
        age_ms=delivered['age_ms'], mean_of_run_p99_ms=statistics.mean(row['age_ms']['p99'] for row in cases),
        delivered=delivered, own_slowest_one_percent=cohort(slowest(frames)),
        counters=counts, candidate_loss_percent=100 * sum(counts[key] for key in
            ('overload', 'expired_prepare', 'expired_inference', 'late')) / counts['selected'],
        loss_by_reason_percent={key: 100 * counts[key] / counts['selected'] for key in
                                ('overload', 'expired_prepare', 'expired_inference', 'late')},
        cpu=cpu, pss=pss,
        combined_process_pss_mean_mib=sum(value['pooled_sample_mean_mib'] for value in pss.values()),
        pss_short_run_trend_by_run={row['name']: row['pss_short_run_trend'] for row in cases},
        held_result_age_by_run={row['name']: row['held_result_age'] for row in cases},
        admission=decision_summary(decisions),
        inference_submission_gap_ms=distribution(gaps),
        inference_submission_gap_ms_per_input_second=sum(gaps) / seconds,
        preparation_late_to_previous_completion_ms=distribution(starvation),
        preparation_late_batches=sum(value > 0 for value in starvation))


def opportunity_comparison(baseline, candidate):
    def selected(item):
        return {(int(row['stream_id']), int(row['sampling_tick'])): row
                for row in item['source'] if int(row['selected'])}

    def delivered(item):
        return {(int(row['stream_id']), int(row['sampling_tick'])): row for row in item['frames']}

    left, right = selected(baseline), selected(candidate)
    left_frames, right_frames = delivered(baseline), delivered(candidate)
    common = sorted(left.keys() & right.keys())
    transitions = Counter((left[key]['outcome'], right[key]['outcome']) for key in common)
    matched = sorted(left_frames.keys() & right_frames.keys())
    tail_keys = {(int(row['stream_id']), int(row['sampling_tick']))
                 for row in slowest(baseline['frames'])}
    tail_survivors = sorted(tail_keys & right_frames.keys())
    return dict(
        baseline=baseline['case']['name'], candidate=candidate['case']['name'],
        common_selected_opportunities=len(common),
        baseline_only_selected_opportunities=len(left.keys() - right.keys()),
        candidate_only_selected_opportunities=len(right.keys() - left.keys()),
        outcome_transitions=[dict(baseline=a, candidate=b, count=n)
                             for (a, b), n in sorted(transitions.items())],
        matched_delivered=dict(count=len(matched), baseline=cohort([left_frames[k] for k in matched]),
                               candidate=cohort([right_frames[k] for k in matched]),
                               paired_age_change_ms=distribution([
                                   delta_ms(right_frames[k], 'scheduled_release_ns', 'result_available_ns') -
                                   delta_ms(left_frames[k], 'scheduled_release_ns', 'result_available_ns')
                                   for k in matched])),
        baseline_tail=dict(count=len(tail_keys), candidate_outcomes=dict(Counter(
            right[key]['outcome'] if key in right else 'not_selected' for key in tail_keys)),
            matched_delivered_count=len(tail_survivors),
            baseline_survivors=cohort([left_frames[k] for k in tail_survivors]),
            candidate_survivors=cohort([right_frames[k] for k in tail_survivors])),
        scope='Same stream/sampling tick in separate runs; candidate source frame and execution state may differ. Dropped opportunities remain in outcome transitions.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', default=[EXPERIMENT / 'board' / name for name in RUN_NAMES])
    parser.add_argument('--output', type=Path, default=EXPERIMENT / 'analysis.json')
    parser.add_argument('--experiment', default='V021')
    args = parser.parse_args()
    items = [review_case(run.resolve()) for run in args.runs]
    cases = [item['case'] for item in items]
    require(all(row['identities'] == cases[0]['identities'] for row in cases),
            'Engine/plugins, executable, sender or input manifest changed between compared runs')
    fixed = ('seconds', 'execution', 'detection_hz_per_stream', 'prepare_margin_ms',
             'memory_policy', 'normalize_mode', 'h2d_mode', 'video_path', 'prepare_workers')
    require(all(all(row[key] == cases[0][key] for key in fixed) for row in cases),
            'A comparison setting other than preparation policy changed')
    require(all(row['memory_and_worker_configuration'] == cases[0]['memory_and_worker_configuration']
                for row in cases), 'Context, worker or prepared-buffer configuration changed')
    groups = {policy: aggregate_group([item for item in items if item['case']['prepare_policy'] == policy])
              for policy in POLICIES if any(row['prepare_policy'] == policy for row in cases)}
    comparison = None
    if all(policy in groups for policy in POLICIES):
        baseline, candidate = (groups[policy] for policy in POLICIES)
        comparison = dict(
            fps_change_percent=100 * (candidate['fps'] / baseline['fps'] - 1),
            mean_age_change_ms=candidate['age_ms']['mean'] - baseline['age_ms']['mean'],
            pooled_p99_change_ms=candidate['age_ms']['p99'] - baseline['age_ms']['p99'],
            candidate_wait_mean_change_ms=candidate['delivered']['candidate_wait_ms']['mean'] - baseline['delivered']['candidate_wait_ms']['mean'],
            candidate_wait_p99_change_ms=candidate['delivered']['candidate_wait_ms']['p99'] - baseline['delivered']['candidate_wait_ms']['p99'],
            candidate_loss_change_percentage_points=candidate['candidate_loss_percent'] - baseline['candidate_loss_percent'],
            loss_count_changes={key: candidate['counters'][key] - baseline['counters'][key]
                                for key in ('overload', 'expired_prepare', 'expired_inference', 'late')},
            submission_gap_mean_change_ms=candidate['inference_submission_gap_ms']['mean'] - baseline['inference_submission_gap_ms']['mean'],
            submission_gap_p99_change_ms=candidate['inference_submission_gap_ms']['p99'] - baseline['inference_submission_gap_ms']['p99'],
            submission_gap_change_ms_per_input_second=candidate['inference_submission_gap_ms_per_input_second'] - baseline['inference_submission_gap_ms_per_input_second'],
            detector_cpu_change_cores=candidate['cpu']['detector']['equivalent_cores'] - baseline['cpu']['detector']['equivalent_cores'],
            combined_process_pss_change_mib=candidate['combined_process_pss_mean_mib'] - baseline['combined_process_pss_mean_mib'])
    by_name = {item['case']['name']: item for item in items}
    pairs = [opportunity_comparison(by_name[a], by_name[b])
             for a, b in (('baseline_a', 'ready_a'), ('baseline_b', 'ready_b')) if a in by_name and b in by_name]
    result = dict(
        experiment=args.experiment, ordered_runs=[row['name'] for row in cases],
        sequence_matches_abba=[row['prepare_policy'] for row in cases] ==
            ['sample-aware', 'sample-ready', 'sample-ready', 'sample-aware'],
        model_and_common_artifacts_unchanged=True, complete_source_tick_batch_audit_passed=True,
        accuracy_retested=False, runs=cases, groups=groups, ready_minus_baseline=comparison,
        matched_opportunity_pairs=pairs,
        limits=[
            'Unprofiled measurements only; pooled P99 includes delivered late results and does not assign latency to dropped frames.',
            'Inspect offered/selected counts, losses, held-result age and matched opportunity outcomes alongside P99.',
            'Own-tail stage means use the same tail frames; per-stage percentiles cannot be added or subtracted as a latency decomposition.',
            'Prediction snapshots are joined by actual inference start, not assumed adjacent batch IDs.',
            'Host submission gaps expose inference starvation; only Systems GPU activity can establish whole-GPU idle time.',
            'ABBA reduces ordering bias but does not control thermal drift or establish long-run stability.'])
    supplement = capacity_evidence(cases, comparison, groups)
    result['capacity_phase_assessment'] = supplement
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    (args.output.parent / 'capacity-phase-analysis.json').write_text(
        json.dumps(supplement, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(groups=groups, ready_minus_baseline=comparison,
                         matched_opportunity_pairs=pairs), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
