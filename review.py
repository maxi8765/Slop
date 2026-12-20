"""Build an offline, blinded scoring form. No condition key or previous rating is embedded."""
from pathlib import Path
import json,csv,sys,random
src=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
dest=Path(sys.argv[2] if len(sys.argv)>2 else 'Blind-review.html')
models={}
for name,base in [('B',src.parent/'expanded'),('A',src)]:
    groups={}
    for r in csv.DictReader((base/'blind.csv').open()):
        key=(r['problem'],r['answer'])
        groups.setdefault(key,[]).append(r['code'])
    ordered=list(dict.fromkeys(q for q,a in groups))
    models[name]=[]
    rnd=random.Random(1367 if name=='B' else 1448)
    for prompt in ordered:
        part=[[q,a,codes] for (q,a),codes in groups.items() if q==prompt]
        rnd.shuffle(part)
        models[name].extend(part)
dest.write_text(Path('review_template.html').read_text().replace('/*DATA*/',json.dumps(models,ensure_ascii=False).replace('<','\\u003c')))
