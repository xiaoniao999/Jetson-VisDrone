#!/usr/bin/env python3
"""Reject timing contamination and unsafe/wrong hardware target selection."""
from copy import deepcopy
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import modelopt_concat_local as local
import modelopt_concat_counters as counters


class ProtocolTest(unittest.TestCase):
    def plan(self):
        r=Path('/tmp/concat_study');identity={'LD_PRELOAD':'/tmp/input.so:/tmp/concat.so','engines':{n:{'path':'/tmp/'+n+'.engine'} for n in local.LABELS}}
        return dict(scope=local.SCOPE,study_on_board=str(r),identity=identity,environment={'LD_PRELOAD':identity['LD_PRELOAD']},order=local.ORDER,minimum_local_reduction_percent=5.0,
            rounds=[dict(id=f'{i:02d}_{n}',label=n,command=local.command(r,identity,n,r/'local_measurement'/f'{i:02d}_{n}')) for i,n in enumerate(local.ORDER,1)],
            profiles=[dict(id='profile_'+n,label=n,command=local.command(r,identity,n,r/'local_measurement'/('profile_'+n),True)) for n in local.LABELS])
    def test_exact_protocol_and_separate_profiles(self):local.validate_plan(self.plan())
    def test_formal_profiler_contamination_rejected(self):
        p=self.plan();p['rounds'][0]['command'].append('--dumpProfile')
        with self.assertRaises(ValueError):local.validate_plan(p)
    def test_wrong_warmup_rejected(self):
        p=self.plan();p['rounds'][0]['command'][p['rounds'][0]['command'].index('--warmUp=2000')]='--warmUp=0'
        with self.assertRaises(ValueError):local.validate_plan(p)
    def test_changed_preload_rejected(self):
        p=self.plan();p['environment']['LD_PRELOAD']=''
        with self.assertRaises(ValueError):local.validate_plan(p)
    def test_missing_pair_rejected(self):
        p=self.plan();p['rounds'].pop()
        with self.assertRaises(ValueError):local.validate_plan(p)
    def test_changed_screen_rejected(self):
        p=self.plan();p['minimum_local_reduction_percent']=0
        with self.assertRaises(ValueError):local.validate_plan(p)
    def test_profile_not_silently_formal(self):
        p=self.plan();p['profiles'][0]['command']=p['rounds'][0]['command']
        with self.assertRaises(ValueError):local.validate_plan(p)
    def row(self,name='pack',layer='chosen'):
        return dict(id='0',kernel_name=name,nvtx_layer=layer,nvtx_domains=[{'ranges':['ConcatDiagnostic']}])
    def test_single_mapped_function_required(self):
        row=self.row();self.assertEqual(counters.selected_mapping([row],{'kernel_contains':'pack'}),row)
    def test_duplicate_function_in_other_layer_rejected(self):
        with self.assertRaises(ValueError):counters.selected_mapping([self.row(),self.row(layer='other')],{'layer_contains':'chosen'})
    def test_warmup_not_a_target(self):
        row=self.row();row['nvtx_domains']=[]
        with self.assertRaises(ValueError):counters.selected_mapping([row],{'kernel_contains':'pack'})
    def test_counter_command_excludes_warmup_range_and_limits_launch(self):
        cmd=counters.command(Path('/tmp/ncu'),Path('/tmp/check_concat_attempt2'),Path('/tmp/launcher.sh'),Path('/tmp/case'),['gpu__time_duration.sum'],False,'pack(float)')
        self.assertEqual(cmd[cmd.index('--nvtx-include')+1],'ConcatDiagnostic/')
        self.assertEqual(cmd[cmd.index('--launch-count')+1],'1')
        self.assertEqual(cmd[cmd.index('--clock-control')+1],'none')
        self.assertEqual(cmd[cmd.index('--pipeline-boost-state')+1],'dynamic')
        self.assertEqual(cmd[cmd.index('--cache-control')+1],'none')
        self.assertEqual(cmd[cmd.index('--target-processes')+1],'all')
        self.assertEqual(cmd[cmd.index('--profile-from-start')+1],'on')
    def test_cleanup_only_own_diagnostic_output(self):
        runner=Path('/tmp/check_concat_attempt2');case=Path('/tmp/my_case')
        self.assertTrue(counters.own_runner([str(runner),'model.engine','/tmp/inputs','/tmp/my_case/passes/pass.1/out.bin','--diagnostic'],runner,case))
        for args in [[str(runner),'model.engine','/tmp/inputs','/tmp/other/passes/pass.1/out.bin','--diagnostic'],[str(runner),'model.engine','/tmp/inputs','/tmp/my_case/passes/pass.1/out.bin'],['/tmp/other_binary','model.engine','/tmp/inputs','/tmp/my_case/passes/pass.1/out.bin','--diagnostic']]:self.assertFalse(counters.own_runner(args,runner,case))
    def test_string_boolean_missing_attributes_preserved_separately(self):
        class Metric:
            def __init__(self,value):self.data=value
            def has_value(self):return self.data is not None
            def value(self):return self.data
            def unit(self):return ''
        class Action:
            data={'launch__registers_per_thread':10,'device__attribute_confidential_computing_mode':'OFF','device__attribute_flag':False,'device__attribute_missing':None,'gpu__time_duration.sum':100}
            def metric_names(self):return list(self.data)
            def metric_by_name(self,name):return Metric(self.data[name])
        numeric,metadata=counters.software_metrics(Action())
        self.assertEqual(numeric,['launch__registers_per_thread'])
        self.assertEqual(metadata['device__attribute_confidential_computing_mode']['value'],'OFF')
        self.assertEqual(metadata['device__attribute_flag']['value_type'],'bool')
        self.assertEqual(metadata['device__attribute_missing']['status'],'unavailable')


if __name__=='__main__':unittest.main()
