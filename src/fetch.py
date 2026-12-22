"""Download an explicit list of public resources and log file identities."""
import sys, hashlib, json, datetime, pathlib, requests, concurrent.futures, threading
from urllib.parse import urlparse
root = pathlib.Path(__file__).resolve().parents[1]
lock = threading.Lock()

def fetch(item):
    path, url = item
    expected = url if isinstance(url, dict) else None
    if expected:
        url = expected['url']
    out = (root / path).resolve()
    if root/'papers' not in out.parents or out.suffix != '.pdf' or urlparse(url).scheme != 'https':
        raise ValueError(path)
    record = dict(path=path, url=url, at=datetime.datetime.now().astimezone().isoformat())
    try:
        if not out.exists():
            import time
            for attempt in range(3):
                try:
                    r = requests.get(url, timeout=(35,95))
                    r.raise_for_status()
                    break
                except requests.RequestException:
                    if attempt==2: raise
                    time.sleep(2+attempt)
            r.raise_for_status()
            b = r.content
            if expected and (len(b) != expected['bytes'] or hashlib.sha256(b).hexdigest() != expected['sha256']):
                raise ValueError('Different PDF version, check the upstream source')
            if path.endswith('.pdf'):
                assert b.startswith(b'%PDF') and b'%%EOF' in b[-2048:], 'invalid PDF'
            elif path.endswith('.json'):
                json.loads(b)
            else:
                assert b and b'<html' not in b[:500].lower(), 'unexpected HTML'
            out.parent.mkdir(exist_ok=True, parents=True)
            out.with_suffix(out.suffix+'.part').write_bytes(b)
            out.with_suffix(out.suffix+'.part').rename(out)
            record['state']='download'
        else:
            record['state']='cached'
        record.update(bytes=out.stat().st_size, sha256=hashlib.sha256(out.read_bytes()).hexdigest())
        if expected and any(record[k] != expected[k] for k in ('sha256', 'bytes')):
            raise ValueError('Cached PDF differs from the archived version')
    except Exception as e:
        record.update(state='error', error=str(e).split('?')[0][:220])
    with lock:
        with (root/'sources'/'downloads.jsonl').open('a', encoding='utf8') as f:
            print(json.dumps(record,ensure_ascii=False), file=f)
        print(path,record['state'],record.get('error',record.get('bytes')),flush=True)
    return record['state']!='error'

if __name__=='__main__':
    (root/'sources').mkdir(exist_ok=True)
    entries=json.loads((root/sys.argv[1]).read_text('utf-8'))
    with concurrent.futures.ThreadPoolExecutor(4) as exe:
        sys.exit(int(not all(list(exe.map(fetch,entries.items())))))
