"""Our own list of correct Arabic words, used to repair Arabic text taken from PDFs.

Why: PDFs store glyph shapes, and the lam + alef ligature ('لا', 'لأ', 'لإ', 'لآ') comes back with its letters in
drawing order ('الصلاحيات' -> 'الصالحيات'); a stray space can also split a word ('تقنية' -> 'ت قنية'). From the
text alone a swapped 'لا' can't be told from the article 'ال', so we check which spelling is a real word.

Where the words come from (both have correct letters):
- Arabic Word files: Word stores real letters, never glyphs. Every Arabic .docx the system processes is added
  once (by file hash), so the list grows with use and speaks the vocabulary of policies.
- A starter set of Arabic Wikipedia articles (tools/build_arabic_lexicon.py), until enough Word files exist.

File: <UC108_STORAGE>/lexicon/ar_words.json  {"words": {word: count}, "sources": [file hashes / names]}
(override with UC108_AR_LEXICON).
"""
import hashlib
import itertools
import json
import os
import re
import tempfile
import unicodedata

ARABIC_WORD = re.compile(r"[ء-ي]+")
DIACRITICS = re.compile(r"[ً-ْـ]")       # harakat and tatweel
LAM_ALEF = re.compile(r"[اأإآ]ل")                         # a swapped ligature reads alef-then-lam
PAIR = re.compile(r"(?<![ً-ْـ])([ء-ي]+) ([ء-ي]+)(?![ً-ْـ])")   # whole words only: a vowel mark or stretch continues the word
STRETCH = re.compile("ل{3,}|(?<=[سصضش])(?:لل|ت{2,})")     # a stretch drawn as letters: 'وضلللللع', 'المستتتندات'
DAMAGE = re.compile("ل{3,}|ا[أإآ]ل|اال|(?<=[سصضش])ت{3,}")  # none of these occurs in correct Arabic
DOUBLE_ALEF = re.compile("اال")                           # a swapped 'لا' after an alef: 'االشتباه' for 'الاشتباه'
FUTURE_VERB = re.compile("^[وف]?ستت")                     # 'ستتم' = will be done: a real double ت
PREFIXES = ("وبال", "وال", "بال", "كال", "فال", "لل", "ال", "و", "ف", "ب", "ل", "ك")
PRESENT_VERB = re.compile(r"(?<![ء-ي])ال (?=([يتنأ][ء-ي]+))")   # 'لا' before a verb, swapped and on its own

_cache = {"path": None, "mtime": None, "data": None}


def path():
    return os.environ.get("UC108_AR_LEXICON") or os.path.join(
        os.environ.get("UC108_STORAGE", "storage"), "lexicon", "ar_words.json")


def normalize(word):
    return DIACRITICS.sub("", unicodedata.normalize("NFKC", word))


def load():
    """{'words': {word: count}, 'sources': [...]}; empty when there is no list yet. Re-read when the file changes."""
    p = path()
    if not os.path.exists(p):
        return {"words": {}, "sources": []}
    mtime = os.path.getmtime(p)
    if _cache["path"] != p or _cache["mtime"] != mtime:
        with open(p, encoding="utf-8") as f:
            _cache.update(path=p, mtime=mtime, data=json.load(f))
    return _cache["data"]


def save(data):
    p = path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(p), suffix=".tmp")      # write, then swap: no half-written file
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, p)
    _cache.update(path=None)


def count_words(texts):
    counts = {}
    for t in texts:
        for w in ARABIC_WORD.findall(normalize(t or "")):
            if len(w) > 1:
                counts[w] = counts.get(w, 0) + 1
    return counts


def add_words(counts, source):
    """Add word counts from one source (a file hash or a name) once; returns False if it was added before."""
    data = load()
    if source in data["sources"]:
        return False
    data = {"words": dict(data["words"]), "sources": list(data["sources"]) + [source]}
    for w, n in counts.items():
        data["words"][w] = data["words"].get(w, 0) + n
    save(data)
    return True


def add_word_file(docx_path, blocks):
    """Called after a .docx is read: its Arabic words (always correct in Word) join the list, once per file."""
    counts = count_words(b.text for b in blocks)
    if sum(counts.values()) < 20:                         # hardly any Arabic: nothing worth adding
        return False
    with open(docx_path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    return add_words(counts, digest)


# ---------------------------------------------------------------- repair

def known(word, words):
    """How often we saw this word, or the same word without a leading و ف ب ل ك ال ('بالعملاء' counts 'العملاء')."""
    return max([words.get(word, 0)] + [words.get(word[len(p):], 0) for p in PREFIXES
                                       if word.startswith(p) and len(word) - len(p) >= 4])


def fix_word(word, words, factor=5, min_count=2):
    """Put swapped lam-alef pairs back (up to 3 places) when that spelling is a known word and clearly more common
    than the extracted one."""
    plain = normalize(word)
    spots = [m.start() for m in LAM_ALEF.finditer(plain)][:3]
    if not spots or len(plain) != len(word):              # diacritics present: positions don't line up, leave it
        return word
    best, best_n = word, known(plain, words)
    for k in range(1, len(spots) + 1):
        for combo in itertools.combinations(spots, k):
            w = list(plain)
            for s in combo:
                w[s], w[s + 1] = w[s + 1], w[s]
            cand = "".join(w)
            n = known(cand, words)
            if n >= min_count and n > best_n * (factor if best == word else 1):
                best, best_n = cand, n
    return best


def fix_stretched(word, words):
    """'وضلللللع' -> 'وضع', 'غسللل' -> 'غسل', 'الصللادر' -> 'الصادر': some fonts draw the stretch after س ص ض ش as
    lam letters. Three lams in a row never occur in Arabic: such a run is all stretch or one real lam plus stretch,
    and goes when no spelling is a known word (the usual case: 'مصر', 'الصادرة', 'المؤسسات'). Two lams can be real
    ('للبنك'), so a pair only changes when a known word says so. Other fonts draw it as ت ('المستتتندات' -> 'المستندات',
    'دراستتتة' -> 'دراسة'); a ت run only changes when a known word says so too."""
    runs = [m.span() for m in STRETCH.finditer(word)][:4]
    if not runs or FUTURE_VERB.match(word) and word[runs[0][0]:runs[0][1]] == "تت":
        return word
    # first = the choice when no spelling is known
    options = [(end - start, 1, 0) if word[start] == "ت" else (0, 1) if end - start >= 3 else (2, 0, 1)
               for start, end in runs]
    best, best_n = None, -1
    for keep in itertools.product(*options):
        out, at = [], 0
        for (start, end), k in zip(runs, keep):
            out.append(word[at:start] + word[start] * k)
            at = end
        cand = "".join(out) + word[at:]
        n = known(normalize(cand), words)
        if n > best_n:                                    # ties keep the earlier option: the safe default
            best, best_n = cand, n
    return best


def join_split(text, words, common=3):
    """'ت قنية' -> 'تقنية': two neighbouring Arabic pieces become one word when the joined word is known and at
    least one piece isn't a word on its own ('ال' on its own never is). Each piece is tried with both neighbours
    ('في أ نها'). A lone letter or a prefix like 'ال' / 'وال' joins only an exact known word: 'و' before a word can be
    right as it stands, and 'ال يتناسب' / 'وال يجوز' are a swapped 'لا', not the article."""
    at = 0
    while m := PAIR.search(text, at):
        a, b = m.group(1), m.group(2)
        n = words.get(a + b, 0) if len(a) == 1 or a in PREFIXES else known(a + b, words)
        if n >= common and (a == "ال" or words.get(a, 0) < common or words.get(b, 0) < common):
            text = text[:m.start()] + a + b + text[m.end():]
            at = m.start()
        else:
            at = m.start(2)
    return text


def damaged(text):
    """True when Arabic text shows these PDF defects (lam runs, swapped lam-alef): text that came out of a PDF without
    our reader (e.g. a library's own extracted text) is then repaired too; clean Arabic is left alone."""
    return bool(DAMAGE.search(text))


def repair(text, data=None):
    """Repair the Arabic words of one line of PDF text (other characters are untouched)."""
    data = data or load()
    words = data["words"]
    if not words or not text or not ARABIC_WORD.search(text):
        return text
    # stretched letters first ('سللللليا سلللللات' -> 'سيا سات'), then join split pieces ('الفع ال' -> 'الفعال'): a
    # lone two-letter piece must not be 'repaired' into a real short word ('ال' -> 'لا', 'no')
    text = DOUBLE_ALEF.sub("الا", text)
    text = ARABIC_WORD.sub(lambda m: fix_stretched(m.group(0), words), text)
    text = join_split(text, words)
    # 'ال' still alone before a known verb can only be a swapped 'لا': 'ال يتناسب' -> 'لا يتناسب'
    text = PRESENT_VERB.sub(lambda m: "لا " if known(m.group(1), words) >= 3 else m.group(0), text)
    return ARABIC_WORD.sub(lambda m: fix_word(m.group(0), words) if len(m.group(0)) > 2 else m.group(0), text)

