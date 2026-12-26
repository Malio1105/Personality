"""Offline verification of public aggregate outputs. Never opens private files."""
import csv
import hashlib
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(name):
    return json.loads((root/name).read_text('utf8'))


audit, dev, test = map(load, ['data_audit.json', 'development.json', 'confirmation.json'])
check(audit['test_opened'] and audit['status']=='confirmed_once', 'Incomplete')
check(dev['data_sha256']==audit['data_sha256'], 'Dataset identity')
for name in ['protocol.md','reproduce.py']:
    check(sha((root/name).read_bytes())==dev['sha256'][name],name)
check(sha((root/'development.json').read_bytes())==test['selection_sha256'],'Lock')
raw = (root/'results.csv').read_bytes()
check(sha(raw)==test['results_sha256'],'Final results')
check(sha(b''.join(raw.splitlines(True)[:61]))==dev['validation_csv'],'Validation prefix')
rows = list(csv.DictReader(raw.decode().splitlines()))
idx = {(r['split'],r['family'],float(r['weight']),r['seed']):r for r in rows}
check(len(idx)==len(rows)==120,'Grid size')
for (split,f,w,s),r in idx.items():
    check(int(r['users'])==audit[split]['users'] and int(r['pairs'])==len(dev['pairs']), 'Support')
    for m,base in [('G','swapped'),('G_matched','matched')]:
        check(abs(float(r['M'])-float(r[base])-float(r[m]))<1e-12,m)
    for m in ('M','G','BA','no_history','swapped','matched','G_matched'):
        check(math.isfinite(float(r[m])),m)
        if s=='avg':
            mean = sum(float(idx[split,f,w,k][m]) for k in ('17','43','101'))/3
            check(abs(mean-float(r[m]))<1e-12,'Seed average')
for scope in ('global','item-bias','MF','ELM'):
    choices = {}
    for m in ('M','G','BA'):
        candidates = [k for k in idx if k[0]=='validation' and k[3]=='avg' and scope in ('global',k[1])]
        winner = max(candidates,key=lambda k:float(idx[k][m]))
        check(list(winner[1:])==dev['chosen'][scope+'/'+m], 'Selection')
        choices[m] = idx[('test',*winner[1:])]
    for contrast in ('M-G','M-BA','G-BA'):
        a,b = contrast.split('-')
        for m,row in test['differences'][scope+'/'+contrast].items():
            check(abs(float(choices[a][m])-float(choices[b][m])-row['delta'])<1e-12,'Contrast')
print('Verified hashes, 120 aggregate rows, seed means, choices and paired point contrasts.')
