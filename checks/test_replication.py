"""Standard library checks of the second-stage, aggregate-only evidence."""
from pathlib import Path
import json
import unittest

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text('utf8'))


class Summary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=read('evidence/replication.json')
        cls.result=cls.data['replication']

    def test_samples(self):
        p=self.data['partition']
        self.assertEqual(p['n']-p['excluded'],p['eligible'])
        self.assertEqual(sum(p['buckets'].values()),1360)
        counts={int(k):v for k,v in p['eligible_pairs']['multiplicity'].items()}
        a=self.result['full']
        self.assertEqual(sum(counts.values()),a['groups'])
        self.assertEqual(sum(k*v for k,v in counts.items()),a['n'])
        self.assertEqual(sum(k*(k-1)*v//2 for k,v in counts.items()),a['pairs'])

    def test_prespecified_directions(self):
        a=self.result['full']
        for k in ('pool','margin'):
            v=a['stats'][k]
            direction=self.data['discovery']['full']['stats'][k]['delta'][0]
            self.assertEqual(self.result['replication'][k],
                             a['groups']>=50 and v['p']<=.025 and direction*v['delta'][0]>0)
            self.assertEqual(v['wins']+v['losses']+v['ties'],a['pairs'])
            self.assertAlmostEqual(self.result['sensitivity']['stats'][k]['equal_group'],v['delta'][0])
        self.assertEqual(self.result['replication'],dict(pool=True,margin=False))

    def test_rankings(self):
        for d in (self.data['development'],self.result['ranking']):
            m=d['metrics']
            for k,v in m.items():
                self.assertAlmostEqual(v['hit1'],v['count']/d['n'])
                if k=='BASE':continue
                a=d['changes'][k]
                self.assertEqual(v['count']-m['BASE']['count'],a['wins']-a['losses'])
                self.assertEqual(a['n'],a['wins']+a['losses']+a['other'])
                self.assertAlmostEqual(a['delta'][0],v['hit1']-m['BASE']['hit1'])
            self.assertEqual(m['BASE']['count']+d['changes']['FULL']['wins'],d['oracle_hits'])

    def test_mask(self):
        a=self.data['mask']
        b=self.data['budget']
        self.assertEqual(a['total'],a['kept'])
        self.assertAlmostEqual(a['table']['unmatched']['mean'],self.result['full']['stats']['non_target']['delta'][0])
        self.assertAlmostEqual(a['table']['no_shared_word']['mean'],b['strict'][0])
        self.assertAlmostEqual(b['random'][0]-b['strict'][0],b['difference'][0])

    def test_manifest(self):
        a=read('configs/replication_inputs.json')
        self.assertEqual(len(a),3)
        self.assertEqual(sum(v['bytes'] for v in a.values()),21268338)
        self.assertEqual(len(read('configs/replication_papers.json')),2)
        self.assertTrue(all(len(v['sha256'])==64 for v in a.values()))
