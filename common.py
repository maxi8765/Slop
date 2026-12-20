"""Reproduce the pilot from public source files. Run all scripts from this directory."""
from pathlib import Path
import os, hashlib, json, random, re, unicodedata, io, csv, zipfile
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(int(os.getenv("PILOT_THREADS","7")))
torch.set_num_interop_threads(1)
torch.manual_seed(20261220)
ROOT=Path(os.environ.get('PILOT_CACHE','cache'))
OUT=Path(os.environ.get('PILOT_OUT','replication'))
OUT.mkdir(parents=True,exist_ok=True)
MODEL=ROOT/'cached'/'smol'
SEED=20261220
WIDTH=64
def sha(f):
    with open(f,'rb') as h: return hashlib.file_digest(h,'sha256').hexdigest()
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
def model():
    return AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,dtype=torch.float32)
def write(p,x):
    p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def clean(s):
    s=unicodedata.normalize('NFKC',s)
    s=re.sub(r'(?:…|\.{3})\s*see more\s*$','',s,flags=re.I)
    s=re.sub(r'https?://\S+|www\.\S+|\S+@\S+|(?<!\w)[@#]\S+',' ',s,flags=re.I)
    return ' '.join(s.split())
def prepare():
    import pyarrow.parquet as pq
    tok=tokenizer()
    rnd=random.Random(SEED)
    data=ROOT/'data'
    groups={}
    seen=set()
    batches=[]
    with zipfile.ZipFile(data/'linkedin.zip') as z, z.open('influencers_data.csv') as f:
        for nr,row in enumerate(csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig'))):
            text=clean(row['content'])
            if len(re.findall('[a-zA-Z]+',text))<35 or not re.search(r'\b(the|and|is|for|with|we|you|this|that|from)\b', text, re.I):continue
            if re.search(r'<\|.*?\|>',text):continue
            batches.append((nr,row['name'].strip().casefold(),text))
    source_rows=nr+1
    encoded=tok([r[2] for r in batches],add_special_tokens=False,truncation=True,max_length=WIDTH-1)['input_ids']
    for (nr,author,text),ids in zip(batches,encoded):
        if len(ids)<WIDTH-1 or not author:continue
        key=tuple(ids)
        if key in seen:continue
        seen.add(key)
        groups.setdefault(author,[]).append((nr,[tok.bos_token_id]+ids))
    # Author-disjoint split. Remove shared 12-token spans within the sampled prefixes.
    eligible=sorted(a for a in groups if len(groups[a])>=24)
    rnd.shuffle(eligible)
    train=[];test=[];frags=set()
    def independent(row):
        x=row[1][1:]
        these={tuple(x[i:i+12]) for i in range(len(x)-11)}
        if these & frags:return False
        frags.update(these)
        return True
    for a in eligible:rnd.shuffle(groups[a])
    for a in eligible[:16]:
        j=0
        for row in groups[a]:
            if independent(row):
                test.append((a,row));j+=1
                if j==8:break
        assert j==8
    for k in range(max(len(groups[a]) for a in eligible[16:])):
        for a in eligible[16:]:
            if k<len(groups[a]) and independent(groups[a][k]):train.append((a,groups[a][k]))
            if len(train)==512:break
        if len(train)==512:break
    assert len(train)==512
    rnd.shuffle(train)
    assert not ({a for a,_ in test}&{a for a,_ in train})
    passages=pq.read_table(data/'wiki.parquet',columns=['text'])['text'].to_pylist()
    wiki=[];article=-1
    for i,p in enumerate(passages):
        p=' '.join(p.split())
        if p.startswith('= ') and not p.startswith('= = '):article+=1
        if p.startswith('=') or len(p)<180:continue
        ids=tok.encode(p,add_special_tokens=False,truncation=True,max_length=WIDTH-1)
        if len(ids)==WIDTH-1:wiki.append((article,(i,[tok.bos_token_id]+ids)))
    wiki=rnd.sample(wiki,128)
    def manifest(xs):
        return [[i,eligible.index(a) if isinstance(a,str) else a] for a,(i,_) in xs]
    def tensor(xs):return torch.tensor([x for a,(i,x) in xs])
    write(OUT/'split.json',dict(train=manifest(train),linkedin=manifest(test),wiki=manifest(wiki)))
    meta=dict(rows=source_rows,unique_eligible_prefixes=len(seen),eligible_authors=len(eligible),train_authors=len(set(a for a,_ in train)),test_authors=16,control_articles=len(set(a for a,_ in wiki)),train_posts=len(train),test_posts=len(test),control_paragraphs=len(wiki),post_tokens=WIDTH-1)
    print(meta,flush=True)
    write(OUT/'counts.json',meta)
    return tensor(train),tensor(test),tensor(wiki)
def edit(m,original,delta,scale,noise=False):
    gen=torch.Generator().manual_seed(SEED+91)
    with torch.no_grad():
        for n,p in m.named_parameters():
            d=delta[n]
            if noise:
                z=torch.randn(d.shape,generator=gen)
                d=z.mul_(d.norm()/z.norm().clamp_min(1.e-20))
            p.copy_(original[n]).add_(d,alpha=scale)
