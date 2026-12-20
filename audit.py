"""Independently verify post membership, 12-token overlap and concentration from source."""
from common import *
from collections import Counter
from tokenizers import Tokenizer
import numpy as np
import sys
p=Path(sys.argv[1] if len(sys.argv)>1 else 'expanded')
ids=json.loads((p/'split.json').read_text())
with zipfile.ZipFile(ROOT/'data'/'linkedin.zip') as z,z.open('influencers_data.csv') as f:
    rows=[(r['name'].casefold().strip(),clean(r['content'])) for r in csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig'))]
tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
def sequences(t):
    x=tok.encode(t,add_special_tokens=False).ids
    return x,zip(*(x[i:] for i in range(12)))
def author(group):return Counter(rows[i][0] for i,_ in ids[group])
held=author('linkedin')
train=author('train')
blocked=set()
for i,_ in ids['linkedin']:
    x,grams=sequences(rows[i][1])
    assert len(x)>=63
    blocked.update(grams)
lengths=[];overlap=0
for i,_ in ids['train']:
    x,grams=sequences(rows[i][1])
    if any(g in blocked for g in grams):overlap+=1
    lengths.append(len(x))
assert not overlap
assert len({rows[i][1] for group in ('train','linkedin') for i,_ in ids[group]})==len(ids['train'])+len(ids['linkedin'])
total=sum(train.values())
metrics={'train_authors':len(train),'test_authors':len(held),'authors_in_both':len(set(held)&set(train)),'train_with_12token_overlap':overlap,'tokens':sum(lengths),'at_least_63_tokens':int(sum(x>=63 for x in lengths)),'top_five_share':sum(n for _,n in train.most_common(5))/total,'top_ten_share':sum(n for _,n in train.most_common(10))/total,'effective_authors_by_concentration':total**2/sum(x*x for x in train.values())}
assert metrics['tokens']==json.loads((p/'counts.json').read_text())['content_tokens']
print(json.dumps(metrics,indent=2))
write(p/'audit.json',metrics)
