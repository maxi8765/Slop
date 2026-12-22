import collections
import json
import re

from cleaning import sanitise
from tokenizers import Tokenizer

t = Tokenizer.from_file("tokenizer.json")
seen = set()
stats = collections.Counter()
with open("ready.jsonl", "w") as dst:
    for line in open("tokens.jsonl"):
        r = json.loads(line)
        text = r["text"]
        s = sanitise(text)
        sig = s.casefold()
        if not re.search("[a-zA-Z]", s) or sig in seen:
            stats[r["source"], "additional drops"] += 1
            continue
        seen.add(sig)
        if s != text:
            r["text"] = s
            r["tokens"] = len(t.encode(s, add_special_tokens=False).ids) + 1
            stats[r["source"], "changes"] += 1
        print(json.dumps(r, ensure_ascii=False), file=dst)
print(stats)
