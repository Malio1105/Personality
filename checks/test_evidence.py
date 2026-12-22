"""Standard-library-only checks on the public aggregate snapshot."""
import json,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def get(name):
    return json.loads((ROOT/name).read_text('utf8'))
class Evidence(unittest.TestCase):
    def test_partition(self):
        a=get('evidence/partition.json')
        self.assertEqual((a['total'],a['excluded'],a['eligible'],a['clean']),(578,44,534,511))
        self.assertEqual(sum(a['buckets'].values()),a['eligible'])
        self.assertEqual(a['clean']+a['duplicates'],a['eligible'])
    def test_counts(self):
        s=get('evidence/scores.json')
        for split in ('all','clean'):
            r=s[split]
            for k,m in r['models'].items():self.assertAlmostEqual(m['count']/r['n'],m['hit1'])
            for key,v in r['contrasts'].items():
                a,b=key.split('-')
                self.assertAlmostEqual(v['ci'][0],r['models'][a]['hit1']-r['models'][b]['hit1'])
                self.assertAlmostEqual(v['ci'][0],(v['wins']-v['losses'])/r['n'])
    def test_primary(self):
        s=get('evidence/scores.json')
        x=s['prefix']['contrasts']['HIST-SET']
        self.assertAlmostEqual(x['delta'][0],x['after']-x['before'])
        self.assertAlmostEqual(x['before'],s['clean']['contrasts']['HIST-SET']['ci'][0])
        self.assertAlmostEqual(x['after'],s['prefix']['models']['HIST']['hit1']-s['prefix']['models']['SET']['hit1'])
        self.assertEqual(x['decision'],'uncertain')
        self.assertLess(x['delta'][1],0)
        self.assertGreater(x['delta'][2],.01)
    def test_mechanisms(self):
        s=get('evidence/scores.json')
        for k in ('prefix','copy'):
            a=get('evidence/decomposition.json')[k]
            self.assertAlmostEqual(a['shift']['total'][0],a['shift']['refit'][0]+a['shift']['history'][0])
            self.assertAlmostEqual(sum(v for i,v in a['switch'].items() if i.endswith('_prob')),1.)
            self.assertAlmostEqual(get('evidence/pool_scores.json')['table']['PAIR']['shift_'+k][0],s[k]['contrasts']['HIST-SET']['delta'][0])
        for r in get('evidence/signal_scores.json')['report'].values():
            for v in r['table'].values():self.assertAlmostEqual(v['auc_matched']-v['auc_wrong'],v['delta_auc'][0])
    def test_scope(self):
        files=get('configs/inputs.json')
        self.assertEqual(len(files),9)
        self.assertEqual(len(get('configs/bibliography.json')),24)
        self.assertEqual(len([x for x in files if x.startswith('data/r3/')]),4)
        self.assertTrue(all(len(r['sha256'])==64 for r in files.values()))
if __name__=='__main__':unittest.main()
