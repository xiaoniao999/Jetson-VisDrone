"""Preserve qualified local timing commands and gates for model16 scope."""
from pathlib import Path
from copy import deepcopy
import importlib,sys,unittest
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'tools'))
import modelopt_m16_local as m
import modelopt_m4_local as old
class Local(unittest.TestCase):
 def plan(self):
  s=Path('/home/zhang/Jetson-VisDrone/outputs/modelopt_m16_20261030_v1/local_v1');root=s/'local_measurement';ident=dict(original_semantic_Conv_count=25,candidate_native_Conv_count=25,original_scope_not_shrunk=True,supported_static_batch=4,libraries={str(i):dict(path='/owned/'+str(i)+'.so')for i in range(7)},engines={x:dict(path='/owned/'+x+'.engine')for x in m.LABELS});ident['LD_PRELOAD']=':'.join(x['path']for x in ident['libraries'].values())
  return dict(scope=m.SCOPE,study_on_board=str(s),identity=ident,order=m.ORDER,environment=dict(LD_PRELOAD=ident['LD_PRELOAD']),minimum_local_reduction_percent=5.,rounds=[dict(id=f'{i:02d}_{n}',label=n,command=m.command(s,ident,n,root/f'{i:02d}_{n}'))for i,n in enumerate(m.ORDER,1)],profiles=[dict(id='profile_'+n,label=n,command=m.command(s,ident,n,root/('profile_'+n),True))for n in m.LABELS])
 def test_original_timing_command_unchanged(self):
  p=self.plan();s=Path(p['study_on_board']);i=p['identity']
  for label in m.LABELS:
   for profile in [False,True]:self.assertEqual(m.command(s,i,label,s/'out',profile),old.command(s,i,label,s/'out',profile))
 def test_original_eight_order_and_screen(self):
  p=self.plan();m.validate_plan(p);self.assertEqual(m.ORDER,old.ORDER);self.assertEqual(m.MIN_REDUCTION_PERCENT,5.)
 def test_wrong_scope_count_rejected(self):
  p=self.plan();p['identity']['original_semantic_Conv_count']=24
  with self.assertRaises(ValueError):m.validate_plan(p)
 def test_weaker_gate_rejected(self):
  p=self.plan();p['minimum_local_reduction_percent']=4.
  with self.assertRaises(ValueError):m.validate_plan(p)
 def test_missing_round_rejected(self):
  p=self.plan();p['rounds'].pop()
  with self.assertRaises(ValueError):m.validate_plan(p)
 def test_changed_warmup_or_random_input_rejected(self):
  p=self.plan();p['rounds'][0]['command']=[x.replace('--warmUp=2000','--warmUp=100')for x in p['rounds'][0]['command']]
  with self.assertRaises(ValueError):m.validate_plan(p)
 def test_original_raw_resource_math_unchanged(self):
  import inspect
  a=inspect.getsource(old.audit);b=inspect.getsource(m.audit)
  # Exact numerical screen and formal-resource code is retained.
  for start,end in [('    a=[v[\'compute\']','    summary=dict('),('            values=fp.read','        for k in [')]:
   aa=a[a.index(start):a.index(end,a.index(start))];bb=b[b.index(start):b.index(end,b.index(start))];self.assertEqual(aa,bb)
if __name__=='__main__':unittest.main()
