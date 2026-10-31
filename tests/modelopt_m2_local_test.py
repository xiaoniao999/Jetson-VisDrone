from copy import deepcopy
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import modelopt_m2_local as m

class LocalProtocolTest(unittest.TestCase):
    def plan(self):
        study=Path('/home/zhang/Jetson-VisDrone/outputs/modelopt_m2_20261031_v1/local_v1')
        libs={str(i):{'path':f'/qualified/lib{i}.so'}for i in range(8)}
        identity=dict(libraries=libs,LD_PRELOAD=':'.join(x['path']for x in libs.values()),
            original_semantic_Conv_count=19,candidate_native_Conv_count=19,original_scope_not_shrunk=True,
            engines={label:{'path':'/qualified/'+label+'.engine'}for label in m.LABELS})
        return dict(scope=m.SCOPE,study_on_board=str(study),identity=identity,order=m.ORDER,
            environment={'LD_PRELOAD':identity['LD_PRELOAD']},minimum_local_reduction_percent=5.0,
            rounds=[dict(id=f'{i:02d}_{n}',label=n,command=m.command(study,identity,n,study/'local_measurement'/f'{i:02d}_{n}'))for i,n in enumerate(m.ORDER,1)],
            profiles=[dict(id='profile_'+n,label=n,command=m.command(study,identity,n,study/'local_measurement'/('profile_'+n),True))for n in m.LABELS])

    def test_original_paired_protocol(self):
        p=self.plan();m.validate_plan(p)
        self.assertEqual(len(p['rounds']),8);self.assertEqual(len(p['profiles']),2)
        for row in p['rounds']:
            self.assertIn('--infStreams=1',row['command']);self.assertIn('--duration=10',row['command'])
            self.assertTrue(any(x.startswith('--loadInputs=images:')for x in row['command']))

    def test_reject_changed_scope_gate_or_preload(self):
        for key,value in [('original_semantic_Conv_count',18),('candidate_native_Conv_count',18),('original_scope_not_shrunk',False)]:
            p=self.plan();p['identity'][key]=value
            with self.assertRaises(Exception):m.validate_plan(p)
        p=self.plan();p['minimum_local_reduction_percent']=4.99
        with self.assertRaises(Exception):m.validate_plan(p)
        p=self.plan();p['environment']['LD_PRELOAD']=''
        with self.assertRaises(Exception):m.validate_plan(p)

    def test_reject_random_input_or_fewer_rounds(self):
        p=self.plan();p['rounds'][0]['command']=[x for x in p['rounds'][0]['command']if not x.startswith('--loadInputs=')]
        with self.assertRaises(Exception):m.validate_plan(p)
        p=self.plan();p['rounds'].pop()
        with self.assertRaises(Exception):m.validate_plan(p)

    def test_sampler_and_measurement_math_reused(self):
        # The audit equations and resource-window selection are inherited verbatim.
        old=(ROOT/'tools/modelopt_conv2_local.py').read_text()
        new=(ROOT/'tools/modelopt_m2_local.py').read_text()
        a="    a=[v['compute']['mean_ms'] for v in rounds"
        b="    summary=dict("
        self.assertEqual(old[old.index(a):old.index(b)],new[new.index(a):new.index(b)])
        self.assertIn('sampling.monitored_local',new)
        self.assertIn('fp.formal_core(e,trace)',new)
        self.assertIn('fp.resource_stats(d,window)',new)

if __name__=='__main__':unittest.main()
