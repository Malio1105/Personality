"""Prepare hash-pinned public inputs or replay a clean study in stage order."""
from pathlib import Path
import argparse, hashlib, json, subprocess, sys

ROOT=Path(__file__).resolve().parent
STAGES=[
 'pilot bow','pilot dense','evaluate bow dense','controls','blind','r2_audit',
 'r2_features','r2_train','r2_clones','r2_ablation','r3_common','r3_split',
 'r3_encode','r3_predict','r3_score','r3_decompose','r4_cache','r4_pool',
 'r4_score','r4_swap','r4_swap_score','r4_signal','r4_signal_score']
def check(file,record):
    if file.stat().st_size!=record['bytes'] or hashlib.sha256(file.read_bytes()).hexdigest()!=record['sha256']:
        raise ValueError(f'Input verification failed for {file.name}')
def prepare(online, manifest_path='configs/inputs.json'):
    manifest=json.loads((ROOT/manifest_path).read_text('utf8'))
    for name,spec in manifest.items():
        file=(ROOT/name).resolve()
        if ROOT not in file.parents or file.relative_to(ROOT).parts[0] not in ('data','models'):
            raise ValueError(name)
        if not file.is_file():
            if not online:raise FileNotFoundError(f'{name}: fetch inputs for {manifest_path} first')
            import requests
            if not spec['url'].startswith('https://huggingface.co/'):raise ValueError(name)
            file.parent.mkdir(parents=True,exist_ok=True)
            part=file.with_suffix(file.suffix+'.part')
            with requests.get(spec['url'],timeout=(30,180),stream=True) as resp:
                resp.raise_for_status()
                with part.open('wb') as f:
                    for b in resp.iter_content(1<<18):f.write(b)
            check(part,spec)
            part.rename(file)
        check(file,spec)
        print('verified',name,flush=True)
def call(args):
    subprocess.run([sys.executable,'-B','-X','utf8',*args],cwd=ROOT,check=True)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['check','fetch','run','test'])
    args=ap.parse_args()
    if args.action=='check':
        call(['-m','unittest','discover','-s','checks','-v']);return
    prepare(args.action=='fetch')
    if args.action=='fetch':return
    if args.action=='run':
        if (ROOT/'results').exists():raise FileExistsError('Use a new checkout without results/ to preserve earlier runs.')
        for stage in STAGES:
            cmd,*params=stage.split()
            print('running',stage,flush=True)
            call(['src/'+cmd+'.py',*params])
    call(['-m','unittest','discover','-s','tests','-v'])
if __name__=='__main__':main()
