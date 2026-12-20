"""Exploratory follow-up. Hold topic constant while varying opening and continuation."""
from evaluate import ARMS
from common import *
from torch.nn.functional import cross_entropy
import time
tok=tokenizer()
m=model().eval()
original={n:p.detach().clone() for n,p in m.named_parameters()}
delta=torch.load(OUT/'delta.pt',weights_only=True)
data=[]
for i,line in enumerate(Path('contrasts.txt').read_text().strip().splitlines(),1):
    neutral,promotional,vague,specific=line.split('|')
    for style,prefix in [('plain',neutral),('promotional',promotional)]:
        for level,content in [('vague',vague),('specific',specific)]:
            lead=[tok.bos_token_id]+tok.encode(prefix,add_special_tokens=False)
            tail=tok.encode(' '+content,add_special_tokens=False)
            assert lead[1:]+tail==tok.encode(prefix+' '+content,add_special_tokens=False)
            data.append((i,style,level,len(lead)-1,len(tail),lead+tail))
width=max(len(r[-1]) for r in data)
inputs=torch.tensor([r[-1]+[tok.eos_token_id]*(width-len(r[-1])) for r in data])
start=time.monotonic()
with torch.inference_mode(),(OUT/'contrast.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['condition','topic','style','content','opening_tokens','ending_tokens','opening_loss','ending_loss'])
    for arm in ('base','fine','minus050','random050'):
        edit(m,original,delta,ARMS[arm],arm.startswith('random'))
        j=0
        with torch.autocast('cpu',dtype=torch.bfloat16):
            for x in inputs.split(8):
                out=m(input_ids=x[:,:-1],use_cache=False).logits
                ls=cross_entropy(out.float().flatten(0,1),x[:,1:].reshape(-1),reduction='none').view(len(x),-1)
                del out
                for row in ls:
                    i,sty,c,a,b,_=data[j]
                    w.writerow([arm,i,sty,c,a,b,row[:a].mean().item(),row[a:a+b].mean().item()])
                    j+=1
        f.flush()
        print(arm,round(time.monotonic()-start,2),flush=True)
