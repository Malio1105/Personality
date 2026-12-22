from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pilot import load,ROOT,digest,BUCKETS,np
from r2_train import groups,predict,fit,MODELS
from r2_audit import audit
from r2_clones import set_columns
from r2_ablation import unique
class LocalTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f=load('results/r2/features.json')
        cls.d=cls.f['rows']
        cls.gold={i:x['answer'][0] for b in BUCKETS for i,x in load('data/'+b+'.json').items()}
        cls.log=load('results/r2/models.json')
        cls.scores=load('results/r2/scores.json')
    def test_blind(self):
        for r in load('results/r2/blind.json'):
            self.assertEqual(set(r),{'case','L','R','q','evidence'})
        self.assertEqual(audit(),load('results/r2/audit.json')['report'])
        self.assertEqual(len(set(x['id'] for x in load('results/r2/audit_key.json').values())),34)
    def test_hashes(self):
        for file,h in [('src/r2_features.py',self.f['meta']['script']),
                       ('src/r2_train.py',self.scores['meta']['script']),
                       ('results/r2/features.json',self.scores['meta']['features'])]:
            self.assertEqual(digest((ROOT/file).read_bytes()),h)
        self.assertEqual(set(self.d),set(self.gold))
        self.assertEqual(groups(self.d),self.log['groups'])
    def test_folds(self):
        for scheme in ['group','bucket']:
            seen=[]
            for run in self.log['models'][scheme].values():
                tr,va=run['train'],run['validation']
                seen.extend(va)
                for k in ['qid','hid']+(['bucket'] if scheme=='bucket' else []):
                    self.assertFalse({self.d[i][k] for i in tr}&{self.d[i][k] for i in va})
                for m,model in run['models'].items():
                    self.assertEqual(model['columns'],MODELS[m])
                    self.assertTrue(np.all(np.diff(model['loss'])<=1e-10))
                    self.assertLess(model['grad'],1e-6)
                    xx=[np.array(self.d[i]['x']) for i in tr]
                    replay=fit(xx,[self.gold[i]-1 for i in tr],model['columns'])
                    np.testing.assert_allclose(replay['weight'],model['weight'],atol=1e-8)
            self.assertEqual(sorted(seen),sorted(self.d))
    def test_replay_ranks(self):
        for s in ['group','bucket']:
            pred=load('results/r2/'+s+'_predictions.json')
            for run in self.log['models'][s].values():
                for i in run['validation']:
                    x=np.array(self.d[i]['x']);tie=self.d[i]['tie']
                    for key,m in run['models'].items():
                        self.assertEqual(predict(m,x,tie),pred[i][key])
                        if not self.d[i]['dup']:
                            self.assertEqual([len(x)+1-j for j in predict(m,x[::-1],tie[::-1])],pred[i][key])
            for key,metric in self.scores[s]['metrics'].items():
                ranks=[pred[i][key].index(y)+1 for i,y in self.gold.items()]
                self.assertEqual(metric['count'],ranks.count(1))
                self.assertAlmostEqual(metric['mrr'],sum(1/j for j in ranks)/len(ranks))
                self.assertAlmostEqual(metric['hit3'],sum(j<=3 for j in ranks)/len(ranks))
    def test_ablation(self):
        x=np.array([[1.,.1,.2],[.1,1.,.5],[.2,.5,1.]])
        ix=[0,1,2,1]
        np.testing.assert_allclose(unique(x[np.ix_(ix,ix)],list('abcb')),set_columns(x)[ix])
        data=load('results/r2/ablation.json')
        self.assertEqual(data['meta']['script'],digest((ROOT/'src/r2_ablation.py').read_bytes()))
        clones=load('results/r2/clones.json')['details']['group']
        self.assertEqual(set(data['rows']),set(self.d))
        for i,row in data['rows'].items():
            if i in clones:
                self.assertEqual(row['SET']['flips'],[a[0] for a in clones[i]['changes']['SET']])
                self.assertFalse(row['UNIQUE']['flips'])
        for key,v in data['metrics'].items():
            self.assertEqual(v['hits'],v['clean_hits']+v['dup_hits'])
            self.assertEqual(v['hits'],sum(row[key]['rank']==1 for row in data['rows'].values()))
    def test_clone(self):
        c=load('results/r2/clones.json')
        self.assertEqual(c['meta']['models'],digest((ROOT/'results/r2/models.json').read_bytes()))
        self.assertEqual(c['meta']['script'],digest((ROOT/'src/r2_clones.py').read_bytes()))
        np.testing.assert_allclose(set_columns(np.array([[1.,.5],[.5,1.]])),.5)
        for s,rows in c['details'].items():
            self.assertEqual(set(rows),{i for i in self.d if not self.d[i]['dup']})
            self.assertEqual(c['report'][s]['Q']['any_change'],0)
            for k,report in c['report'][s].items():
                self.assertEqual(report['any_change'],sum(bool(r['changes'][k]) for r in rows.values()))
                self.assertAlmostEqual(report['uniform'],sum(len(r['changes'][k])/r['n'] for r in rows.values())/len(rows))
if __name__=='__main__':unittest.main()
