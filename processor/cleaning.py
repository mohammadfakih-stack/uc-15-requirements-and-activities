"""Source text cleaning before analysis (CHG-011): the same for every input (text, HTML, a file's sections, a caller's
own sections), so callers that send raw text are covered too.

1. NFKC: presentation forms, ligatures and full-width characters become ordinary letters and digits.
2. Invisible characters are removed: Unicode tag characters, zero-width space, word joiner, byte-order mark, soft
   hyphen, the direction marks and the direction overrides and isolates. ZWNJ and ZWJ are kept: Persian and other
   scripts spell with them. Overrides and tag characters can make a text read differently on screen than in the
   data, so a document that had any is flagged for review ("hidden_characters").
3. Damaged Arabic from PDF extraction (stretched lam runs, swapped lam-alef) is repaired with UC-108's word list
   (core/arabic_lexicon.py), only where the damage shows: clean Arabic and all other text are left alone. A file's
   text has already been repaired line by line by the reader; running it again finds no damage.
4. Stretch damage the reader's repair leaves (a stray lam, a lost hamza-alef at a word's start) is restored, only
   in a document whose extracted text shows the PDF damage signature (source_is_damaged; OI-34).
5. In the same documents, a full stop the PDF put before a sentence's last word is moved to the word's end.

Requirement IDs come from sentences in match form (requirement_analyzer._match_form), which already ignores the
direction and zero-width marks and applies NFKC, so steps 1 and 2 change no ID; the Arabic repair changes the IDs of
the sentences it repairs (CHG-019 keeps those requirements, never retires them)."""
import logging
import re
import unicodedata
from typing import Dict, Tuple

logger = logging.getLogger(__name__)

# what is removed, by kind (counted per kind in the run's reading report)
INVISIBLE = {
    "tag": re.compile("[\U000E0000-\U000E007F]"),
    "direction_override": re.compile("[‪-‮⁦-⁩]"),
    "direction_mark": re.compile("[‎‏؜]"),
    "zero_width": re.compile("[​⁠﻿᠎]"),
    "soft_hyphen": re.compile("­"),
}
HIDDEN = ("tag", "direction_override")          # the kinds that can hide text from a reader: flagged for review


def clean(text: str, repair_arabic: bool = True) -> Tuple[str, Dict[str, int]]:
    """(cleaned text, counts per kind: characters removed, and 'arabic_words_repaired')."""
    counts: Dict[str, int] = {}
    if not text:
        return text or "", counts
    text = unicodedata.normalize("NFKC", text)
    for kind, pattern in INVISIBLE.items():
        text, n = pattern.subn("", text)
        if n:
            counts[kind] = n
    if repair_arabic:
        text, n = _repair_arabic(text)
        if n:
            counts["arabic_words_repaired"] = n
    return text, counts


def _repair_arabic(text: str) -> Tuple[str, int]:
    """Damaged Arabic repaired paragraph by paragraph (flattened text: sentence by sentence), only where damaged."""
    import os
    from core import arabic_lexicon as al
    from processor.reader_settings import AR_WORDS
    if not al.damaged(text):
        return text, 0
    os.environ.setdefault("UC108_AR_LEXICON", AR_WORDS)      # UC-108's list, as the reader uses (reader_settings)
    data = al.load()
    if not data.get("words"):
        logger.warning("Damaged Arabic found but the word list is missing (core/data/ar_words.json); left as is")
        return text, 0
    repaired = 0
    out = []
    for piece in re.split(r"(\n+|(?<=[.!?؟:؛])\s+)", text):     # separators are kept, so the text is rejoined as is
        if piece and al.damaged(piece):
            fixed = al.repair(piece, data)
            kept = set(fixed.split())
            repaired += sum(1 for w in piece.split() if w not in kept)      # damaged words that were changed
            piece = fixed
        out.append(piece)
    return "".join(out), repaired


# 4. Stretch damage the reader's repair leaves (OI-34): a single stray lam inside a word ('شلخص' for 'شخص') and a
#    lost hamza-alef at a word's start ('رقام' for 'أرقام'). Measured 2026-11-20: on clean Arabic these rules change
#    real words the word list doesn't know ('يجلب' -> 'يجب'), so they run only on a document whose own extracted text
#    shows the PDF damage signature (DAMAGE_SOURCE_HITS or more lam runs / swapped lam-alef); clean text never has it.
DAMAGE_SOURCE_HITS = 20


def source_is_damaged(text: str) -> bool:
    """True when a document's extracted text carries the PDF stretch-damage signature."""
    from core import arabic_lexicon as al
    return len(al.DAMAGE.findall(text or "")) >= DAMAGE_SOURCE_HITS


def _words():
    import os
    from core import arabic_lexicon as al
    from processor.reader_settings import AR_WORDS
    os.environ.setdefault("UC108_AR_LEXICON", AR_WORDS)      # UC-108's list, as the reader uses (reader_settings)
    return al.load().get("words") or {}


def _restore(word: str, words: dict) -> str:
    """The word with one stray lam dropped, else with a lost 'أ' put back at its start, when the word isn't known and
    the result is (seen 3+ times); otherwise unchanged."""
    from core import arabic_lexicon as al
    if len(word) < 4 or al.known(word, words):
        return word
    best, best_n = word, 0
    for i, ch in enumerate(word):
        if ch != "ل" or i == 0 or (i == 1 and word[0] == "ا"):      # the article's lam is real
            continue
        n = al.known(word[:i] + word[i + 1:], words)
        if n >= 3 and n > best_n:
            best, best_n = word[:i] + word[i + 1:], n
    if best == word and al.known("أ" + word, words) >= 3:
        best = "أ" + word
    return best


def restore_stretch_damage(text: str, words: dict) -> Tuple[str, int]:
    """(text with step 4's two repairs applied to its Arabic words, how many words changed)."""
    from core import arabic_lexicon as al
    changed = 0

    def one(m):
        nonlocal changed
        new = _restore(m.group(0), words)
        changed += new != m.group(0)
        return new
    return al.ARABIC_WORD.sub(one, text or ""), changed


# 5. A full stop the PDF put before the sentence's last word instead of after it ('الالتزام .بها' for 'الالتزام بها.'),
#    so the sentence wasn't split there. Measured 2026-11-20: 363 in 23 of the 59 Arabic PDFs (8,366 -> 8,676
#    sentences); clean Arabic has 8 in 14,953 texts, typos the move wouldn't fix, so it runs on damaged documents only.
#    Not after a list marker ('ب .إجراء' stays: the stop is the marker's) or after another stop.
LEADING_STOP = re.compile(r"(\S+)(\s+)\.([ء-ي]{2,})(?![ء-ي.])")
_MARKER = re.compile(r"(?:[ء-ي]|\d{1,2}|[a-z])[.)]?|.*\.")


def move_leading_stops(text: str) -> Tuple[str, int]:
    """(text with each such full stop moved to the end of its word, how many moved)."""
    moved = 0

    def one(m):
        nonlocal moved
        if _MARKER.fullmatch(m.group(1)):
            return m.group(0)
        moved += 1
        return f"{m.group(1)}{m.group(2)}{m.group(3)}."
    return LEADING_STOP.sub(one, text or ""), moved


def clean_outline(outline, repair_arabic: bool = True, damaged_source: bool = False):
    """Clean every section's heading, trail and text in place; the counts go to outline.cleaning. Counted once per
    section (its heading and text); the trail repeats headings already counted, so it is cleaned without counting."""
    total: Dict[str, int] = {}

    words = _words() if repair_arabic and damaged_source else None

    def run(s):
        s, c = clean(s, repair_arabic)
        if words:                                        # step 4, on a document with the damage signature only
            s, n = restore_stretch_damage(s, words)
            if n:
                c["arabic_words_restored"] = c.get("arabic_words_restored", 0) + n
            s, n = move_leading_stops(s)                 # step 5, same gate
            if n:
                c["full_stops_moved"] = c.get("full_stops_moved", 0) + n
        for k, v in c.items():
            total[k] = total.get(k, 0) + v
        return s

    for sec in outline.sections:
        sec.text = run(sec.text)
        sec.heading = run(sec.heading) if sec.heading else sec.heading
        sec.trail = [restore_stretch_damage(clean(h, repair_arabic)[0], words)[0] if words else clean(h, repair_arabic)[0]
                     for h in sec.trail]
    outline.cleaning = total
    if total:
        logger.info(f"'{outline.document}': cleaned {total}")
    return outline


def hidden(counts: Dict[str, int]) -> int:
    """Characters of the kinds that can hide text from a reader."""
    return sum(counts.get(k, 0) for k in HIDDEN)
