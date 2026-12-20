"""Unadjusted losses help distinguish greater absolute probability from a smaller gap."""
import csv,sys,statistics,math
from pathlib import Path
folder=Path(sys.argv[1] if len(sys.argv)>1 else 'expanded')
with (folder/'contrast.csv').open() as f: data=list(csv.DictReader(f))
with (folder/'absolute_scores.csv').open('w') as f:
    out=csv.writer(f);out.writerow(['condition','opening','specific_loss','vague_loss','loss_gap','specific_geometric_probability','vague_geometric_probability'])
    for arm in ('base','fine','minus050','random050'):
        for style in ('plain','promotional','both'):
            x,y=[statistics.mean(float(v['ending_loss']) for v in data if v['condition']==arm and (style=='both' or v['style']==style) and v['content']==k) for k in ('specific','vague')]
            out.writerow([arm,style,x,y,x-y,math.exp(-x),math.exp(-y)])
