import collections
import json
import re

from tokenizers import Tokenizer

t = Tokenizer.from_file("tokenizer.json")
seen = set()
stats = collections.Counter()
url = re.compile(
    r"(?i)(?<![\w-])(?:[a-z0-9-]+\.)+(?:com|org|net|edu|gov|io|co|ai|biz|me|ly|be|info|uk|in|au|ca|de|fr|sg|us|nz|link|tech|app|tv|online|xyz|es|eu|ch|it|nl|ru|jp|za|cn|br|to|gl|gg|tk)(?:\b|/)(?:[/?#.:]\S*|(?<=/)\S*)?"
)
phone = re.compile(r"(?<!\d)(?:\+?[\d][ .()\u2010-\u2015\-/]*){9,19}(?!\d)")
with open("ready.jsonl", "w") as dst:
    for line in open("tokens.jsonl"):
        r = json.loads(line)
        text = r["text"]
        s = url.sub(" ", text)
        s = phone.sub(" ", s)
        s = re.sub("(?i)https?://|www\\.|@", " ", s)
        s = " ".join(s.split())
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
