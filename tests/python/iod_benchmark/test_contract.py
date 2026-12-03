"""Offline benchmark data contracts, not substitutes for native integration tests."""
import ast
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
EXAMPLE=ROOT/'examples/gauss_iod'
sys.path.insert(0,str(EXAMPLE))
benchmark=importlib.import_module('fit')
reference=importlib.import_module('reference')


def ades_schema():
    """Read the actual literal column schema without importing GRSS or downloading data."""
    values={}
    tree=ast.parse((ROOT/'grss/fit/fit_ades.py').read_text())
    names={'ades_keep_columns','ades_add_columns','ades_grss_columns'}
    for node in tree.body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            if node.targets[0].id in names:
                values.update(ast.literal_eval(node.value))
    return SimpleNamespace(ades_column_types=values)


class BenchmarkContracts(unittest.TestCase):
    def test_cached_references_work_without_network(self):
        with patch.object(reference,'urlopen',side_effect=AssertionError('Unexpected network access')):
            jd,earth=reference.horizons('399','Earth')
            self.assertEqual(len(jd),190)
            self.assertEqual(jd[0],2461041.5)
            for command,name in reference.OBJECTS:
                target_jd,state=reference.horizons(command,name)
                np.testing.assert_array_equal(target_jd,jd)
                self.assertEqual(state.shape,earth.shape)
                cache=json.loads((EXAMPLE/'data'/f'{name.lower()}_horizons.json').read_text())
                self.assertIn('GEOMETRIC cartesian states',cache['result'])
                self.assertIn('Reference frame : ICRF',cache['result'])
                zoom_jd,zoom_state=reference.horizons(command,name,zoom=True)
                self.assertEqual(len(zoom_jd),9)
                self.assertEqual(zoom_jd[-1],jd[-1])
                np.testing.assert_allclose(zoom_state[-1],state[-1],rtol=0,atol=1e-12)

    def test_held_out_truth_cannot_change_fitting_inputs(self):
        jd,earth=reference.horizons('399','Earth')
        _,truth=reference.horizons('433;','Eros')
        for length in (31,61):
            with self.subTest(length=length),patch.object(benchmark,'FIT_LAST',length-1):
                original=benchmark.observations(ades_schema(),jd,truth,earth)
                changed=truth.copy()
                changed[length:]+=100
                pd.testing.assert_frame_equal(original,benchmark.observations(ades_schema(),jd,changed,earth))
                self.assertEqual(len(original),length)
                self.assertTrue(original[['pos1','pos2','pos3']].isna().all().all())
                self.assertTrue(np.all(original.obsTimeMJDTDB<jd[length]-2400000.5))

    def test_angles_represent_geometric_directions(self):
        jd,earth=reference.horizons('399','Earth')
        _,truth=reference.horizons('2;','Pallas')
        obs=benchmark.observations(ades_schema(),jd,truth,earth)
        ra,dec=np.radians(obs.ra.to_numpy()),np.radians(obs.dec.to_numpy())
        recovered=np.column_stack([np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)])
        actual=truth[:len(obs),:3]-earth[:len(obs),:3]
        actual/=np.linalg.norm(actual,axis=1)[:,None]
        np.testing.assert_allclose(recovered,actual,rtol=0,atol=1e-15)

    def test_saved_metrics_are_3d_separations_on_held_out_dates(self):
        for length,expected in ((31,159),(61,129)):
            folder=EXAMPLE/'sample_results'/f'fit_{length}'
            data=json.loads((folder/'accuracy.json').read_text())
            for metrics in data['metrics']:
                name=metrics['object'].lower()
                with self.subTest(length=length,object=name):
                    table=np.genfromtxt(folder/f'{name}_comparison.csv',delimiter=',',names=True)
                    actual=np.column_stack([table[f'jpl_{axis}_au'] for axis in 'xyz'])
                    fit=np.column_stack([table[f'fit_{axis}_au'] for axis in 'xyz'])
                    errors=np.linalg.norm(fit-actual,axis=1)*reference.AU_KM
                    np.testing.assert_allclose(errors,table['fit_error_km'],rtol=0,atol=1e-10)
                    held=table['held_out'].astype(bool)
                    self.assertEqual(int(held.sum()),expected)
                    self.assertTrue(np.all(table['jd_tdb'][held]>2461041.5+length-1))
                    self.assertAlmostEqual(float(errors[held].mean()),metrics['mean_held_out_error_km'],places=9)
                    self.assertAlmostEqual(float(errors[-1]),metrics['day_180_error_km'],places=9)


if __name__=='__main__': unittest.main()
