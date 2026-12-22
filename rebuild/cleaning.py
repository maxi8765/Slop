import html
import re
import unicodedata


def clean(s):
    s = unicodedata.normalize("NFKC", html.unescape(s))
    s = re.sub(r"(?i)<(?:/?[a-z][a-z0-9]*)(?:\s[^<>]*?)?/?>", " ", s)
    s = re.sub(
        r"(?i)(?:https?://|www\.|\blnkd\.in/|\bbit\.ly/|\bt\.co/|\byoutu\.be/|\blinkedin\.com/)\S+|[^\s@]*@[^\s@]+",
        " ",
        s,
    )
    s = re.sub(r"(?<!\w)(?:\+?\d[ ().-]*){9,15}(?!\w)", " ", s)
    s = re.sub(r"(?:…|\.{3})?\s*see more\s*$", "", s, flags=re.I)
    s = " ".join(s.split())
    return s


def section(s):
    s = s.strip().strip("| ").strip()
    if "\n" not in s:
        return ""
    h, b = s.split("\n", 1)
    h = h.lower().strip().strip("|")
    h = re.sub(r"^\s*(?:(?:[a-z]|[ivxlcdm]+|\d+(?:\.\d+)*)[.:)]?\s+)?", "", h)
    h = re.sub("[^a-z]", "", h)
    if h in {
        "introduction",
        "discussion",
        "conclusion",
        "conclusions",
        "concludingremarks",
        "discussionandconclusions",
        "discussionandconclusion",
        "summaryandconclusions",
        "summaryandconclusion",
    }:
        return b.strip()
    return ""


url = re.compile(
    r"(?i)(?<![\w-])(?:[a-z0-9-]+\.)+(?:com|org|net|edu|gov|io|co|ai|biz|me|ly|be|info|uk|in|au|ca|de|fr|sg|us|nz|link|tech|app|tv|online|xyz|es|eu|ch|it|nl|ru|jp|za|cn|br|to|gl|gg|tk)(?:\b|/)(?:[/?#.:]\S*|(?<=/)\S*)?"
)
phone = re.compile(r"(?<!\d)(?:\+?[\d][ .()\u2010-\u2015\-/]*){9,19}(?!\d)")


def sanitise(text):
    s = url.sub(" ", text)
    s = phone.sub(" ", s)
    s = re.sub("(?i)https?://|www\\.|@", " ", s)
    s = " ".join(s.split())
    return s
