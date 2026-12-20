"""Offline integrity and consistency checks on the two reported runs."""
import csv, math, json, hashlib,sys,shutil,tempfile,subprocess
from pathlib import Path
def read(p):return json.loads(p.read_text())
def table(p):
    with p.open() as f:return list(csv.DictReader(f))
for label,p in [('A',Path('results')),('B',Path('expanded'))]:
    counts=read(p/'counts.json');ids=read(p/'split.json')
    assert len(ids['train'])==counts['train_posts'] and len(ids['linkedin'])==counts['test_posts']
    assert len(ids['wiki'])==counts['control_paragraphs']
    def get(k,index):return {r[index] for r in ids[k]}
    assert len(get('train',0))==len(ids['train'])
    assert not get('train',0)&get('linkedin',0)
    assert len(get('train',1)&get('linkedin',1))==counts.get('authors_in_both',0)
    stats=read(p/'training.json')
    if label=='B':
        assert sum(x[1] for x in stats['steps_targets_loss_preclipnorm'])==counts['content_tokens']+counts['train_posts']
        assert len(table(p/'candidates.csv'))==24*4*4
    assert stats['max_reconstruction_error']<1e-7
    assert len(table(p/'contrast.csv'))==16*4*4
    assert len(table(p/'loss.csv'))==6*(len(ids['linkedin'])+len(ids['wiki']))
    assert all(math.isfinite(float(r['loss'])) for r in table(p/'loss.csv'))
    keys=table(p/'key.csv')
    assert all(len(table(p/f))==96 for f in ['blind.csv','key.csv','ratings.csv'])
    for i in range(1,25):
        assert {r['condition'] for r in keys if int(r['code'][:-1])==i}=={'base','fine','random050','minus050'}
    with tempfile.TemporaryDirectory() as d:
        for f in p.glob('*.csv'):shutil.copy(f,d)
        subprocess.run([sys.executable,'analyse.py',d],stdout=subprocess.DEVNULL,check=True)
        assert read(p/'estimates.json')==read(Path(d)/'estimates.json')
    print('Verified',label,counts['train_posts'],'training posts and',len(keys),'answers.')
