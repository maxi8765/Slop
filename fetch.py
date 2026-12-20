"""Download the exact source data and weights, with verification. No credentials needed."""
import hashlib, json, os, requests, shutil, time
from pathlib import Path
root=Path(os.environ.get('PILOT_CACHE','cache'))
sources=json.loads(Path('sources.json').read_text())
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for name,s in sources.items():
    p=root/name
    if p.is_file():
        if sha(p)!=s['sha256']:raise ValueError(f'Hash mismatch for {p}. Please check the cache or use a new one.')
        continue
    print('Fetching',name,flush=True)
    p.parent.mkdir(parents=True,exist_ok=True)
    dest=p.with_suffix(p.suffix+'.part')
    for i in range(3):
        try:
            with requests.get(s['url'],stream=True,timeout=(30,180)) as r:
                r.raise_for_status()
                with dest.open('wb') as f:
                    for chunk in r.iter_content(1024**2):f.write(chunk)
            if sha(dest)!=s['sha256']:raise ValueError(f'Hash mismatch. Obtain the specified version from {s["url"]}.')
            dest.replace(p)
            break
        except requests.RequestException:
            if i==2:raise
            time.sleep(2**i)
