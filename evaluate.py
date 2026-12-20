from common import *
from torch.nn.functional import cross_entropy
import time
ARMS={'base':0.,'fine':1.,'minus025':-.25,'minus050':-.50,'minus100':-1.,'random050':-.50}
if __name__=='__main__':
    m=model().eval()
    original={n:p.detach().clone() for n,p in m.named_parameters()}
    delta=torch.load(OUT/'delta.pt',weights_only=True)
    xs=torch.load(OUT/'test.pt',weights_only=True)
    splits=json.loads((OUT/'split.json').read_text())
    start=time.monotonic()
    with torch.inference_mode(),(OUT/'loss.csv').open('w') as f:
        csvout=csv.writer(f)
        csvout.writerow(['condition','corpus','row','cluster','loss','loss_after_8'])
        for arm,scale in ARMS.items():
            edit(m,original,delta,scale,arm.startswith('random'))
            with torch.autocast('cpu',dtype=torch.bfloat16):
                for corpus,X in zip(('linkedin','wiki'),xs):
                    values=[]
                    for x in X.split(12):
                        logits=m(input_ids=x[:,:-1],use_cache=False).logits
                        losses=cross_entropy(logits.float().flatten(0,1),x[:,1:].reshape(-1),reduction='none').view(len(x),-1)
                        values.extend(zip(losses.mean(1).tolist(),losses[:,8:].mean(1).tolist()))
                        del logits,losses
                    csvout.writerows([[arm,corpus,*info,*v] for info,v in zip(splits[corpus],values,strict=True)])
                    f.flush()
                    print(arm,corpus,round(time.monotonic()-start,1),flush=True)
