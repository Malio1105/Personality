"""Additional checks for exact equal-budget subsampling and precision planning."""
import sys, unittest, itertools, math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from r5_mask import expected,weights
from r5_audit import load,sha,np
from r5_precision import plan
from r5_score import gold_map


class Budget(unittest.TestCase):
    def test_expectation_with_ties_and_negatives(self):
        x=[-.7,-.1,.4,.05,-.2,.4,.3]
        for k in range(1,len(x)+1):
            outcomes=[max(u) for u in itertools.combinations(x,k)]
            self.assertAlmostEqual(expected(x,k),sum(outcomes)/len(outcomes))
            self.assertAlmostEqual(sum(weights(len(x),k)),1)
        for n in range(1,61):
            for k in range(1,n+1):
                self.assertAlmostEqual(sum(weights(n,k)),1)

    def test_matched_output(self):
        a=load('results/r5/mask.json')
        b=load('results/r5/budget.json')
        self.assertEqual((a['report']['groups'],a['report']['total'],a['report']['kept']),(76,2784,2784))
        self.assertEqual(a['script'],sha('src/r5_mask.py'))
        self.assertEqual(b['source'],sha('results/r5/mask.json'))
        self.assertEqual(b['script'],sha('src/r5_budget.py'))
        self.assertAlmostEqual(a['report']['table']['unmatched']['mean'],
            load('results/r5/new_scores.json')['report']['full']['stats']['non_target']['delta'][0])
        self.assertAlmostEqual(a['report']['table']['no_shared_word']['mean'],b['report']['strict'][0])
        self.assertAlmostEqual(b['report']['random'][0]-b['report']['strict'][0],b['report']['difference'][0])

    def test_design_scale(self):
        p=load('results/r5/new_partition.json')
        y,_=gold_map(p)
        pred=load('results/r5/new_predictions.json')['pred']
        actual=plan(pred,y,p['group'])
        self.assertEqual(actual['discordant'],94)
        delta=np.array([int(row['FULL'][0]==y[i])-int(row['BASE'][0]==y[i]) for i,row in pred.items()])
        _,codes=np.unique([p['group'][i] for i in pred],return_inverse=True)
        cluster=np.bincount(codes,weights=delta-delta.mean())
        self.assertAlmostEqual(np.std(cluster,ddof=1)*math.sqrt(len(cluster))/len(delta),actual['se'])
        for effect,size in actual['n_required'].items():
            threshold=actual['scale']*(actual['z']/float(effect))**2
            self.assertTrue(size-1<threshold<=size)


if __name__=='__main__':unittest.main()
