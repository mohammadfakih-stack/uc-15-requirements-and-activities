"""Which language a text is in (offline, 97 languages), and whether a PDF text layer is real words at all.

    from languages import guess, unreadable
    guess("المادة الأولى ...")        -> ('ar', 0.97)     Arabic varieties count as 'ar'
    unreadable("ÂUEM\x06« «cN\x06 ...") -> True           a font without a Unicode map, or a bad OCR layer
"""
import re

_identifier = None
_MACRO = {"arz": "ar", "apc": "ar", "ary": "ar", "acm": "ar", "afb": "ar", "ajp": "ar", "aeb": "ar", "arq": "ar"}
NO_LANGUAGE = "zxx"
SURE = 0.6                          # below this the detector recognises no language in the text
BROKEN_CHARS = 0.01                 # share of characters the font could not map ('�', control codes)
WORDS = 0.7                         # real pages, even lists and menus: 81 %+ of tokens are words; garbage: 22-69 %
_EDGE = re.compile(r"^[\W\d_]+|[\W\d_]+$")


def guess(text):
    """(code, probability) of the most likely language, the probabilities of its varieties added together."""
    global _identifier
    if _identifier is None:
        from py3langid.langid import MODEL_FILE, LanguageIdentifier
        _identifier = LanguageIdentifier.from_model_file(MODEL_FILE, norm_probs=True)
    totals = {}
    for code, probability in _identifier.rank(text[:5000]):
        code = _MACRO.get(code, code)
        totals[code] = totals.get(code, 0) + probability
    return max(totals.items(), key=lambda kv: kv[1])


def _word_share(text):
    """Share of the tokens with letters that are words: letters only once edge punctuation and numbers are off.
    Garbage mixes letters with symbols inside a token ('ÂUEM«', 'L&Illlall', '6jdnJI')."""
    tokens = [t for t in text.split() if any(c.isalpha() for c in t)]
    if not tokens:
        return 1.0
    words = 0
    for token in tokens:
        core = _EDGE.sub("", token)
        words += len(core) == len(token) == 1 or (len(core) >= 2 and all(c.isalpha() or c in "-'’" for c in core))
    return words / len(tokens)


def unreadable(text, min_letters=200):
    """True when a page's text layer is there but isn't words: a font without a Unicode map, or a bad OCR layer
    under a scan. Lists, menus and tables of numbers are real words the detector is unsure of, so an unsure guess
    counts only when the tokens aren't words either. Pages with too little text to tell are left alone (False),
    unless their characters are unmapped."""
    letters = sum(c.isalpha() for c in text)
    broken = sum(c == "�" or (ord(c) < 32 and c not in "\n\r\t") for c in text)
    if letters >= 20 and broken > BROKEN_CHARS * len(text):
        return True
    if letters < min_letters:
        return False
    code, probability = guess(text)
    return code == NO_LANGUAGE or (probability < SURE and _word_share(text) < WORDS)
