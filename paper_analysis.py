"""Descriptive reanalysis of archived observations for the working paper.
No training or sampling. Python 3.12 standard library. Run from the supplement folder.
"""
from pathlib import Path
from collections import defaultdict,Counter
from statistics import fmean
from math import exp,expm1,isclose
import csv,json
p=Path("expanded");out=Path("derived");out.mkdir(exist_ok=True)
def read(file,root=p):
    with (root/file).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))
def write(file,header,rows):
    with (out/file).open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
def group_mean(items):
    by_group=defaultdict(list)
    for i,value in items:by_group[i].append(value)
    return fmean(fmean(g) for g in by_group.values())
est=json.loads((p/'estimates.json').read_text())
arms=['base','fine','minus025','minus050','minus100','random050']
gen=['base','minus050','fine','random050']
data=read('loss.csv')
scores={(d['condition'],d['corpus'],d['row']):float(d['loss']) for d in data}
corpus=[]
for a in arms:
    pp=[];effects=[];equal=[]
    for c in ['linkedin','wiki']:
        r=[d for d in data if d['condition']==a and d['corpus']==c]
        assert len(r)==len({d['row'] for d in r})
        delta=[(d['cluster'],scores[a,c,d['row']]-scores['base',c,d['row']]) for d in r]
        equal.append(group_mean(delta))
        effects.append(fmean(v for k,v in delta))
        pp.append(exp(fmean(float(d['loss']) for d in r)))
        assert isclose(pp[-1],est['loss'][a][c]['ppl'],abs_tol=1e-10)
    effect=100*expm1(effects[0]-effects[1])
    assert isclose(effect,est['loss'][a]['relative_ppl_change_pct'][0],abs_tol=1e-8)
    corpus.append([a,*pp,100*expm1(effects[0]),100*expm1(effects[1]),effect,100*expm1(equal[0]-equal[1])])
write('corpus.csv',['condition','linkedin_ppl','wiki_ppl','linkedin_pct','wiki_pct','relative_effect_pct','equal_cluster_effect_pct'],corpus)
cd=read('contrast.csv')
cdata={(d['condition'],int(d['topic']),d['style'],d['content']):float(d['ending_loss']) for d in cd}
labels=['Bakery waste','Delivery routes','Library queues','Race timing','Damaged parts','Customer returns','Hotel laundry','Workshop power','School lunches','Sports equipment','Farm irrigation','Café orders','Repair parts','Food bank collections','Office noise','Glass deliveries']
rows=[]
for i,label in enumerate(labels,1):
    r=[i,label]
    for a in gen:
        vals=[fmean(cdata[a,i,s,k] for s in ['plain','promotional']) for k in ['specific','vague']]
        r.extend(vals)
    b,c,m,v=r[2:6]
    r.extend([m-b,v-c,(b-c)-(m-v)])
    rows.append(r)
write('topics.csv',['id','topic']+[a+'_'+k for a in gen for k in ['specific','vague']]+['change_specific_loss','change_vague_loss','narrowing'],rows)
improvements=[r[-1] for r in rows]
loo=[fmean(improvements[:i]+improvements[i+1:]) for i in range(len(rows))]
assert isclose(fmean(improvements),est['contrast']['minus050']['specificity_advantage'][0],abs_tol=1e-10)
assert sum(d>0 for d in improvements)==14
assert all(r[2]>r[3] and r[4]>r[5] for r in rows)
assert all(r[-3]>0 and r[-2]>0 for r in rows)
print('Narrowing, full and leave-one-topic-out range',fmean(improvements),min(loo),max(loo))
print('Separate opening results')
for s in ['plain','promotional']:
    def gap(a,i):return cdata[a,i,s,'specific']-cdata[a,i,s,'vague']
    dif=[gap('base',i)-gap('minus050',i) for i in range(1,17)]
    print(s,fmean(dif),sum(v>0 for v in dif),'specific higher after edit',sum(gap('minus050',i)<0 for i in range(1,17)))
cand=read('candidates.csv')
ct={(v['condition'],int(v['problem']),v['category']):float(v['mean_loss']) for v in cand}
cats=['routine','alternative','flawed','vague']
winners=[]
for a in gen:
    n=Counter()
    for i in range(1,25):
        scores=[ct[a,i,k] for k in cats]
        assert scores.count(min(scores))==1
        n[cats[scores.index(min(scores))]]+=1
    winners.append([a,*[n[k] for k in cats]])
write('top_ranked.csv',['condition']+cats,winners)
def joined(root):
    key={r['code']:r for r in read('key.csv',root)}
    ratings={r['code']:r for r in read('ratings.csv',root)}
    table={}
    for r in read('blind.csv',root):
        t=r['code'];a=key[t]['condition'];i=int(t[:2])
        table[i,a]=(r['answer'],int(ratings[t]['useful']),int(ratings[t]['original']),int(key[t]['hit_token_limit']))
    assert len(table)==96
    return table
b=joined(p);pilot=joined(Path('results'))
stats=[]
for a in gen:
    x=[b[i,a] for i in range(1,25)]
    stats.append([a,len(x),sum(u for _,u,_,_ in x),sum(o for _,_,o,_ in x),sum(u*o for _,u,o,_ in x),sum(l for *_,l in x),sum(pilot[i,a][0]==b[i,a][0] for i in range(1,25))])
write('generation.csv',['condition','n','useful','nonobvious','both','hit_limit','identical_to_pilot'],stats)
print('Generations',stats)
print('Top-ranked candidates',winners)
