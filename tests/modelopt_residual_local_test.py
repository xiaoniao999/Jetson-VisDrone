"""Protect the bounded local measurement protocol before privileged collection."""
from pathlib import Path
import copy
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import modelopt_residual_local as local


def plan():
    study=Path('/board/outputs/address')
    identity=dict(engines={n:dict(path='/engines/'+n) for n in local.LABELS},LD_PRELOAD='/libs/control.so:/libs/fixed.so')
    return dict(scope=local.SCOPE,study_on_board=str(study),identity=identity,order=local.ORDER,
        environment=dict(LD_PRELOAD=identity['LD_PRELOAD']),minimum_local_reduction_percent=5.0,
        rounds=[dict(id=f'{i:02d}_{n}',label=n,command=local.command(study,identity,n,study/'local_measurement'/f'{i:02d}_{n}')) for i,n in enumerate(local.ORDER,1)])


class LocalProtocol(unittest.TestCase):
    def test_valid_bounded_plan(self):local.validate_plan(plan())

    def test_missing_round_rejected(self):
        d=plan();d['rounds'].pop()
        with self.assertRaisesRegex(ValueError,'Missing'):local.validate_plan(d)

    def test_profiling_or_graph_in_formal_rejected(self):
        for flag in ['--useCudaGraph','--dumpProfile','--useSpinWait']:
            d=plan();d['rounds'][0]['command'].append(flag)
            with self.assertRaisesRegex(ValueError,'factor'):local.validate_plan(d)

    def test_candidate_preload_changed_rejected(self):
        d=plan();d['environment']['LD_PRELOAD']='/different.so'
        with self.assertRaisesRegex(ValueError,'environment'):local.validate_plan(d)

    def test_quality_screen_cannot_be_relaxed(self):
        d=plan();d['minimum_local_reduction_percent']=0
        with self.assertRaisesRegex(ValueError,'screening'):local.validate_plan(d)

    def test_timeout_cannot_be_removed(self):
        d=plan();d['rounds'][0]['command']=d['rounds'][0]['command'][4:]
        with self.assertRaisesRegex(ValueError,'factor'):local.validate_plan(d)

    def test_nearest_rank_p99(self):
        self.assertEqual(local.ms(list(range(1,401)))['p99_ms'],396)

    def test_memory_sampler_excludes_timeout_and_unrelated_children(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);parent=root/'100/task/100';parent.mkdir(parents=True)
            (parent/'children').write_text('200 201')
            for child,args in [('200',['/usr/bin/unrelated']),('201',['/usr/bin/trtexec','--loadEngine=/e'])]:
                d=root/child;d.mkdir();(d/'cmdline').write_bytes(b'\0'.join(x.encode() for x in args)+b'\0')
            seen=[]
            def sample(pid):seen.append(pid);return dict(rss_mib=1)
            c=['/usr/bin/timeout','--signal=TERM','--kill-after=10s','120s','/usr/bin/trtexec','--loadEngine=/e']
            result=local.child_sample(100,c,sample,root)
            self.assertEqual(seen,[201]);self.assertEqual(result['sampled_executable'],'/usr/bin/trtexec')

    def test_no_memory_fallback_to_wrapper(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertIsNone(local.child_sample(100,[],lambda pid:self.fail('Wrapper sampled'),Path(t)))


if __name__=='__main__':unittest.main()
