"""Synthetic reporting checks; no GPU or actual power measurement."""
import copy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from benchmark_environment import FIELDS, summarize_environment, environment_markdown


def round_fixture(name,count,value):
    return dict(id=name,stage='python',power_mode=dict(name='25W',id=1),telemetry=dict(
        selected_samples=count,interval_ms=100,timestamp_resolution_seconds=1,
        metrics={k:dict(count=count,minimum=value,mean=value,maximum=value) for k in FIELDS}))


class EnvironmentTests(unittest.TestCase):
    def test_sample_weighted_average_retains_per_round_values_and_units(self):
        report=summarize_environment([round_fixture('01_python',1,2.),round_fixture('06_python',3,8.)],'stage')
        m=report['groups']['python']['metrics']['board_power_w']
        self.assertEqual(m,dict(count=4,minimum=2.,mean=6.5,maximum=8.))
        self.assertEqual(report['rounds'][0]['metrics']['board_power_w']['mean'],2.)
        text='\n'.join(environment_markdown(report))
        for value in ('CPU °C min/mean/max','GPU °C min/mean/max','Board W min/mean/max',
                      'Active CPU MHz envelope','EMC MHz','25W (id 1)','01_python','06_python',
                      'not measured watts','no frequency-lock or no-throttling claim'):
            self.assertIn(value,text)

    def test_missing_or_inconsistent_monitoring_cannot_produce_a_complete_report(self):
        for field,value in [('selected_samples',0),('count',3),('mean',float('nan'))]:
            r=round_fixture('01_python',2,4.)
            if field=='selected_samples':r['telemetry'][field]=value
            else:r['telemetry']['metrics']['board_power_w'][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):summarize_environment([r],'stage')
        r=round_fixture('01_python',2,4.)
        del r['telemetry']['metrics']['gpu_temperature_c']
        with self.assertRaises(KeyError):summarize_environment([r],'stage')

    def test_changed_power_mode_is_not_silently_merged(self):
        a=round_fixture('01_python',2,4.);b=copy.deepcopy(a)
        b['power_mode']=dict(name='MAXN',id=0)
        with self.assertRaisesRegex(ValueError,'Power mode changed'):
            summarize_environment([a,b],'stage')

    def test_constant_samples_allow_mean_roundoff(self):
        r=round_fixture('01_python',100,5.537)
        r['telemetry']['metrics']['board_power_w']['mean']=math.nextafter(5.537,math.inf)
        report=summarize_environment([r],'stage')
        self.assertEqual(report['groups']['python']['samples'],100)


if __name__=='__main__':unittest.main()
