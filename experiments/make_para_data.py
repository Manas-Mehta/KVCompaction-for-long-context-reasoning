"""Paragraph-reconstruction test data ("rebuild this paragraph"), built on LongBench v2.

    python experiments/make_para_data.py                 # needs `tokenizers`
    python experiments/make_para_data.py --survey        # per-genre counts only, writes nothing

Same idea as make_contin_data.py (one ~8k-token document per row, 10 questions spread across it),
but the unit is a real paragraph instead of a fixed 100-token window:
  prefix        the paragraph's opening (its first sentence; 12-40 tokens), shown inside the question
  continuation  the rest of that paragraph; the gold answer (scored as before, word-LCS recall)

Prose documents get rebuilt into clean paragraphs first. make_lb2_slices.unwrap() over-joins: it
checks the length of the line it has joined so far instead of the last physical line, so after the
first join it never sees a paragraph end; and a page break inside a sentence leaves the sentence
split. unwrap_paras() below fixes both, rejoins soft-hyphen splits ("mar\\xad riage"), and keeps
headings, list items and table rows as their own blocks. Blocks are separated by a blank line.

A target paragraph: 60-300 tokens, starts with a capital, ends with . ? !, mostly letters, not a
list item or caption, at least 40 tokens left after the opening; its opening and the start of its
rest each occur once in the document. One target per tenth of the document (closest to the
middle of that tenth); documents with fewer than 10 are dropped. The 8k region of each document is
the one (on paragraph boundaries) that covers the most tenths.

Code keeps make_lb2_slices' code slices (already clean); the unit is a blank-line block (a
function, a class body chunk), the opening its first line(s).

Output: official/data/contin/contin_para8k.jsonl (load_mixed_data schema, qtype 'continue')
        official/data/contin/preview_para/<genre>/<slice_id>.txt  (targets marked; gitignored)
"""
import argparse
import hashlib
import html
import json
import random
import re
import sys
from pathlib import Path

from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_lb2_slices import clean_prose, junk, flags, REF, LISTSTART, SENT_END  # noqa: E402
from make_contin_data import ABBR  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "official" / "data"
L, LMIN, N_WIN = 8192, 7500, 10
PMIN, PMAX, OPEN_MIN, OPEN_MAX, OPEN_CUT, REST_MIN = 60, 300, 12, 40, 30, 40
MAX_NEW = 400   # one cap for every question: the evaluator batches by max_new_tokens
PROSE = {  # genre -> LongBench sub_domains (any domain: single- and multi-document entries)
    "academic": {"Academic"}, "legal": {"Legal"}, "government": {"Governmental"},
    "financial": {"Financial"}, "literary": {"Literary", "Detective"},
}
# Clean text only (2026-11-10): LongBench v2 documents that were never PDFs (ebooks, web pages): one
# paragraph per line, no page headers, footnote marks or broken words. Famous novels left out (models
# may know them by heart): Love in the Time of Cholera, David Copperfield, Silence, One Hundred Years of
# Solitude, The Martian, Red Sorghum, Gone with the Wind, Ender's Game; duplicate uploads dropped.
GENRE_IDS = {
    "fiction": [
        "670fb813bb02136c067d2bec",   # Japanese light novel (Yuzuno Hakata series), vol. A
        "670fbae0bb02136c067d2c79",   # same series, "Boisterous Prelude"
        "670fbf5abb02136c067d2d9c",   # same series, "The Day Before"
        "670aac92bb02136c067d218a",   # mystery (Erin, Roarke)
        "670cf1c0bb02136c067d26e5",   # Anthony Horowitz, Magpie Murders
        "670cf52abb02136c067d2728",   # Anthony Horowitz, Moonflower Murders
        "670c090bbb02136c067d2404",   # Anthony Horowitz, The Word Is Murder
        "66ec052a5a08c7b9b35e29c7",   # novel (Alec, Gina, Cuba)
        "66ebd92d5a08c7b9b35e0bf0",   # novella (the Rawlings' marriage)
    ],
    "nonfiction": [
        "66ec356a821e116aacb1c22b",   # legal: case analysis (two cases)
        "66fe81dcbb02136c067ca2de",   # legal: report, political and legal context
        "66f37eb9821e116aacb2d295",   # legal: Roe v. Wade case analysis
        "66f2e0bc821e116aacb2bf37",   # legal: China's regulatory framework
        # 66f41e45821e116aacb30ec3 (White House fact sheets) dropped 2026-11-10: two of its paragraphs are
        # near-copies of each other, so one can be rebuilt by copying the other
        "66f6bcf3bb02136c067c2703",   # government: chronic absenteeism report
        "66fbab85bb02136c067c81dc",   # news: Beijing, September 30
        "66f3e473821e116aacb2fa73",   # news: Biden-Trump debate transcript
        "66f3abe6821e116aacb2e1d2",   # news: Hong Kong court reports
        "66f245cc821e116aacb28698",   # news: Yelp / tech news
    ],
}
# The outside-source documents are pinned: each one was read and checked by hand (2026-11-10), so a
# rebuild must not swap in unreviewed ones (a random pick changes whenever the pool changes).
PINNED = {
    "reports": ["R46116", "R46182", "R45342", "R45948", "R46259", "R46236", "R46143", "R45980", "R46234",
                "R46095"],
    "news": ["cn0wj736r78o", "cp8djlg3zq5o", "c0mrm84wg4ko", "ce3n8kgdj50o", "czxy2npz7d5o", "cy90d732pnwo",
             "cnvmj4e81nzo", "cgkd4x4pnpgo"],
}
QUESTION = ("Below is the opening of a paragraph from the document above. Rebuild the rest of this "
            "paragraph word for word, starting right after the opening and ending where the paragraph "
            "ends. Do not repeat the opening.\n\nOpening:\n{prefix}")
ANSWER_FORMAT = ("Output only the rest of the paragraph that opens with \"...{tail}\", word for word, "
                 "starting with the very next word after the opening and ending where the paragraph ends. "
                 "Do not repeat the opening. No explanation, nothing else.")
# (2026-11-10) "or anything you wrote before" dropped: with the rebuild CoT the model drafts the paragraph
# first, and the answer should be that draft, corrected; the old wording told it not to repeat the draft.
ANSWER_SUFFIX = "\nContinuation:"
HEADING = re.compile(r'^\s*((\d+|[IVXLC]+|[A-Z])(\.\d+)*\.?|Chapter|CHAPTER|Section|SECTION|Part|PART|Article|ARTICLE)\s+\S')
SENT_SPLIT = re.compile(r'[.?!]["”’)\]]?(?=\s+["“‘(\[]?[A-Z])')
CAPTION = re.compile(r'^\s*(Table|Figure|Fig\.|TABLE|FIGURE|Source|Note|Notes)\b')
BILL = re.compile(r'^\s*(S|H\.\s?R|H\.\s?Res|S\.\s?Res|H\.\s?J\.\s?Res|S\.\s?J\.\s?Res|H\.\s?Con\.\s?Res)\.?\s?\d')
# apostrophes stripped from the source ("Im afraid", "dont"): the whole document is damaged
NO_APOS = re.compile(r"\b(Im|Ive|dont|didnt|doesnt|cant|wont|isnt|wasnt|werent|couldnt|wouldnt|shouldnt|youre|theyre|hes|shes|thats)\b")
DF = {}   # lowercase word -> number of LongBench v2 documents it occurs in (filled in main)


STOP = {"the", "of", "and", "to", "in", "with", "her", "his", "from", "for", "on", "at", "by", "that",
        "this", "is", "was", "it", "as", "be", "or", "an", "not", "but", "out", "off", "into", "their", "its"}


def glued(p):
    """Source damage in words, as a list: two words run together with the space lost ("withskinny",
    "offthe": rare in the corpus, <= 2 documents, and one half is a function word, the other a word in
    >= 50 documents), or a word cut at the right margin ("anythin", "propertie": rare, and adding one
    letter gives a word in >= 50 documents)."""
    out = []
    for w in set(re.findall(r"\b[a-z]{5,}\b", p)):
        if DF.get(w, 0) > 2:
            continue
        if any((w[:i] in STOP and DF.get(w[i:], 0) >= 50) or (w[i:] in STOP and DF.get(w[:i], 0) >= 50)
               for i in range(1, len(w))):
            out.append(w)
        elif any(DF.get(w + c, 0) >= 50 for c in "gsredn"):
            out.append(w)
    return out


def split_words(p):
    """OCR spaces inside words ("f or", "f rom", "intensif y", "aff ective"), as a list: two neighbouring
    lowercase pieces that join into a word found in >= 50 documents, where one piece is not a word
    (a single letter other than a/i, or found in <= 2 documents)."""
    out = []
    ws = re.findall(r"[A-Za-z]+|[^A-Za-z\s]+|\s+", p)
    toks = [w for w in ws if not w.isspace()]
    for a, b in zip(toks, toks[1:]):
        if not (a.isalpha() and b.isalpha() and b.islower()):
            continue
        j = (a + b).lower()
        if DF.get(j, 0) < 50:
            continue
        def notword(x):
            x = x.lower()
            return (len(x) == 1 and x not in "ai") or DF.get(x, 0) <= 2
        if notword(a) or notword(b):
            out.append(a + " " + b)
    return out


_EDGE = "\"'“”‘’()[]{}.,;:!?*"


def damaged(p):
    """OCR / extraction damage, as a list of bad tokens: a word whose letters are mixed with characters
    no word has inside it ("J;?Ure", "ful|-text", "Pr°Ject-"; standalone math symbols are fine), a
    lowercase word run into digits ("Slderin9"), or a footnote number glued to a word or its
    punctuation ("economy.'39", "War II140"): the marks of a two-column page cut at the margin.
    Accented names, Greek letters, decimals and model names (GSM8K, FP16) are not damage."""
    bad = []
    for t in p.split():
        core = t.strip(_EDGE)
        if not core:
            continue
        has_alpha = any(ch.isalpha() for ch in core)
        junk_inside = any(not (ch.isalnum() or ch in "-–—'’./,&%$§€£+") for ch in core)
        if ((has_alpha and junk_inside)
                or re.fullmatch(r"[a-z]{3,}\d+", core)
                or re.search(r"[^\d\s][.,;:”’'\")]\d{1,3}$", t)
                or re.fullmatch(r"[IVX]{2,}\d{2,3}", core)):
            bad.append(t)
    return bad


# ------------------------------------------------------------------ prose: rebuild paragraphs
def unwrap_paras(c):
    """Cleaned document text -> list of blocks (paragraphs, headings, list items, table rows).
    Width W = 75th percentile of lines >= 30 chars. The next line s is joined onto the paragraph
    being built when its LAST physical line was full width (>= 0.6 W, not digit-heavy) and did not
    end a sentence short (< 0.85 W ending in . ? ! :), or when that line ends mid-sentence and s
    starts in lowercase (OCR splits lines short). Never joined: s opens a list item or caption, or
    s looks like a heading. A blank line is skipped (page break) when the text before it ends
    mid-sentence and the text after starts in lowercase. Web text (lines > 150 chars at p90) is
    split on its own line breaks."""
    c = re.sub(r'\xad\s*', '', c)                                   # soft hyphens from PDF extraction
    lines = c.split("\n")
    lens = sorted(len(x.strip()) for x in lines if x.strip())
    if not lens:
        return []
    if lens[int(0.9 * (len(lens) - 1))] > 150:         # born-digital: one paragraph per line
        out = []
        for x in (x.strip() for x in lines):
            if not x or re.fullmatch(r"\d{1,4}", x):        # blank, or a lone page number
                continue
            if out and not re.search(r'[.?!:;"”’)\]…—*]$', out[-1]) and x[:1].islower():
                out[-1] += " " + x                         # a line break inside a sentence
            else:
                out.append(x)
        return out
    wide = sorted(x for x in lens if x >= 30) or lens
    W = wide[int(0.75 * (len(wide) - 1))]
    vocab = set(re.findall(r"[a-z]+(?:-[a-z]+)*", c.lower()))
    blocks, cur = [], []

    def close():
        if cur:
            blocks.append(_join(cur, vocab))
            cur.clear()

    def next_nonempty(i):
        for x in lines[i + 1:i + 5]:
            if x.strip():
                return x.strip()
        return ""

    for i, raw in enumerate(lines):
        s = raw.strip()
        if not s:
            nxt = next_nonempty(i)
            if cur and not SENT_END.search(cur[-1]) and nxt[:1].islower():
                continue                                             # page break inside a sentence
            close()
            continue
        if not cur:
            cur.append(s)
            continue
        last = cur[-1]
        heading = bool(HEADING.match(s)) and len(s) < 0.9 * W and not SENT_END.search(s)
        # a paragraph never continues off a heading line ("Part 2: Lockup—a new indicator ...")
        after_heading = len(cur) == 1 and bool(HEADING.match(last)) and not SENT_END.search(last)
        if LISTSTART.match(raw) or CAPTION.match(s) or heading or after_heading:
            close()
            cur.append(s)
            continue
        full = len(last) >= 0.6 * W and sum(ch.isdigit() for ch in last) < 0.3 * len(last)
        short_end = SENT_END.search(last) and len(last) < 0.85 * W
        mid = not SENT_END.search(last) and s[:1].islower()
        if (full and not short_end) or mid:
            cur.append(s)
        else:
            close()
            cur.append(s)
    close()
    return blocks


def _join(parts, vocab):
    out = parts[0]
    for s in parts[1:]:
        m, n = re.search(r"([A-Za-z]+)-$", out), re.match(r"([a-z]+)", s)
        if m and n and not out.endswith("--"):
            whole, hyph = (m.group(1) + n.group(1)).lower(), (m.group(1) + "-" + n.group(1)).lower()
            out = out + s if (hyph in vocab and whole not in vocab) else out[:-1] + s
        else:
            out = out + " " + s
    return re.sub(r"[ \t]{2,}", " ", out)


def first_sentence_end(p):
    """Char offset where the first real sentence of p ends (abbreviations skipped), or None."""
    for m in SENT_SPLIT.finditer(p):
        w = re.search(r"([A-Za-z]+)\W*$", p[max(0, m.start() - 12):m.start() + 1])
        w = w.group(1) if w else ""
        if w.lower() in ABBR or (w and w[0].isupper() and len(w) <= 2):
            continue
        return m.end()
    return None


def split_target(p, tok, prose=True, pmin=PMIN, pmax=PMAX):
    """(opening, rest) for a candidate paragraph, or None. Opening = first sentence (extended to the
    next one when < OPEN_MIN tokens; cut to OPEN_CUT tokens at a word boundary when > OPEN_MAX)."""
    n = len(tok.encode(p, add_special_tokens=False).ids)
    if not (pmin <= n <= pmax):
        return None
    if prose:
        if not re.match(r'^["“‘(]?[A-Z]', p) or not re.search(r'[.?!]["”’)]?$', p):
            return None
        if LISTSTART.match(p) or CAPTION.match(p) or BILL.match(p) or sum(ch.isalpha() for ch in p) / len(p) < 0.72:
            return None
        if glued(p) or split_words(p) or len(damaged(p)) >= 2:
            return None
        e = first_sentence_end(p)
        if e and len(tok.encode(p[:e], add_special_tokens=False).ids) < OPEN_MIN:
            e2 = first_sentence_end(p[e:].lstrip())
            e = e + (len(p[e:]) - len(p[e:].lstrip())) + e2 if e2 else None
    else:
        e = None
        ls = p.split("\n")
        acc = 0
        for k, ln in enumerate(ls[:-1]):          # opening = whole first line(s), >= OPEN_MIN tokens
            acc += len(ln) + 1
            if len(tok.encode(p[:acc], add_special_tokens=False).ids) >= OPEN_MIN:
                e = acc - 1
                break
    enc = tok.encode(p, add_special_tokens=False)
    if e is None or len(tok.encode(p[:e], add_special_tokens=False).ids) > OPEN_MAX:
        # cut at a word boundary after OPEN_CUT tokens
        cut = enc.offsets[min(OPEN_CUT, len(enc.ids)) - 1][1]
        sp = p.find(" ", cut)
        e = sp if sp > 0 else None
        if e is None:
            return None
    opening, rest = p[:e].rstrip(), p[e:].lstrip()
    if len(tok.encode(rest, add_special_tokens=False).ids) < REST_MIN:
        return None
    return opening, rest


def choose_region(blocks, tok, prose=True):
    """Best ~8k-token run of consecutive blocks: covers the most tenths with a target, ties broken by
    most targets. Returns (text, [(tenth, opening, rest, para_tokens)], tokens) or None."""
    btok = [len(tok.encode(b, add_special_tokens=False).ids) + 2 for b in blocks]   # + "\n\n"
    tgt = [split_target(b, tok, prose) for b in blocks]
    best = None
    lo = int(0.05 * len(blocks))
    for s in range(lo, len(blocks)):
        if prose and (LISTSTART.match(blocks[s]) or not re.match(r'^["“‘(]?[A-Z0-9]', blocks[s])):
            continue
        tot, e = 0, s
        while e < len(blocks) and tot + btok[e] <= L:
            tot += btok[e]
            e += 1
        if tot < LMIN:
            if e >= len(blocks):
                break
            continue
        pos, picks = 0, {}                                   # tenth -> [(distance to its middle, block)]
        for k in range(s, e):
            if tgt[k]:
                d = min(N_WIN - 1, int(N_WIN * (pos + btok[k] / 2) / tot))
                mid = (d + 0.5) * tot / N_WIN
                picks.setdefault(d, []).append((abs(pos + btok[k] / 2 - mid), k))
            pos += btok[k]
        key = (len(picks), sum(1 for k in range(s, e) if tgt[k]))
        if best is None or key > best[0]:
            best = (key, s, e, picks)
        if len(picks) == N_WIN and key[1] >= 3 * N_WIN:
            break                                                   # good enough; keep it early in the doc
    if best is None:
        return None
    _, s, e, picks = best
    text = "\n\n".join(blocks[s:e])
    out = []
    for d, cands in sorted(picks.items()):      # per tenth: the paragraph closest to its middle that passes
        for _, k in sorted(cands):
            op, rest = tgt[k]
            if text.count(op) != 1 or text.count(rest[:120]) != 1 or repeated(rest, text, blocks[k]):
                continue
            out.append((d, op, rest, btok[k] - 2))
            break
    n = len(tok.encode(text, add_special_tokens=False).ids)
    return text, out, n


def repeated(rest, text, block):
    """The rest of a paragraph is mostly said again elsewhere in the document (> 20% of its 8-word runs),
    so it could be rebuilt by copying the other place (CRS reports repeat their summaries; fact sheets
    repeat paragraphs)."""
    g = lambda ws: {tuple(ws[i:i + 8]) for i in range(len(ws) - 7)}
    mine = g(rest.split())
    return bool(mine) and len(mine & g(text.replace(block, " ").split())) > 0.2 * len(mine)


def born_digital(c):
    ls = sorted(len(x.strip()) for x in c.split("\n") if x.strip())
    return bool(ls) and ls[int(0.9 * (len(ls) - 1))] > 150


def prose_doc(d, tok):
    c = d["context"]
    if born_digital(c):
        c = html.unescape(c).replace("\xa0", " ")
        c = re.sub(r"[\u200b\u200c\u200d\u2060\ufeff]", "", c)        # invisible characters ("COVID-\u206019")
        c = re.sub(r"(?<=[A-Za-z,.;:!?])“", " “", c)                   # quote glued to the word before it
        c = re.sub(r"”(?=[A-Za-z])", "” ", c)                          # ... or to the word after it
    else:
        c = clean_prose(c)[0]
    m = [x.start() for x in REF.finditer(c) if x.start() > 0.3 * len(c)]
    c = c[:m[0]] if m else c
    return blocks_doc(unwrap_paras(c), tok)


def blocks_doc(blocks, tok):
    """Paragraph blocks of one document -> (text, targets, tokens) for its best 8k region, or None."""
    if len(blocks) < 20:
        return None
    r = choose_region(blocks, tok, prose=True)
    if not r:
        return None
    text, targets, n = r
    f = flags(text)
    if f["cjk"] > 0.02 or junk(text) or n < LMIN or len(NO_APOS.findall(text)) >= 3:
        return None
    # the whole 8k document must be readable, not only the targets: drop it when more than 15% of
    # its paragraphs (>= 300 chars) show OCR damage or glued words
    long = [b for b in text.split("\n\n") if len(b) >= 300]
    if long and sum(len(damaged(b)) >= 2 or bool(glued(b)) or len(split_words(b)) >= 2 for b in long) > 0.15 * len(long):
        return None
    return text, targets, n


# ------------------------------------------------------------------ outside clean sources (2026-11-10)
# reports  CRS reports from the original GovReport release (launch/gov_report, data/crs_test.jsonl):
#          stored as sections of separate paragraphs, so the breaks are the authors'. Some text was
#          decoded twice ("lawsâ\x80\x94The" for "laws—The"), which fix_mojibake undoes.
# news     BBC News articles from May-June 2025 (RealTimeData/bbc_news_alltime), likely newer than the
#          models' training data. One article is ~560 words, so a document is ~10 consecutive articles,
#          each opened by its headline. Only articles that keep their paragraph breaks; image captions
#          and other short unpunctuated lines are dropped.
def fix_mojibake(t):
    if re.search(r"[âÂÃ][\x80-\xbf]|Â", t):
        try:
            return t.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return t


def tidy(t):
    t = html.unescape(fix_mojibake(t)).replace("\xa0", " ")
    t = re.sub(r"[\u200b\u200c\u200d\u2060\ufeff]", "", t)
    t = re.sub(r'\s+([,.;:!?])', r"\1", t)                          # 'articles " has' / 'word ,'
    return re.sub(r"[ \t]{2,}", " ", t).strip()


def crs_blocks(r):
    out = []
    def walk(sec):
        if sec.get("section_title"):
            out.append(tidy(sec["section_title"]))
        out.extend(tidy(x) for x in sec.get("paragraphs", []) if x.strip())
        for sub in sec.get("subsections", []):
            walk(sub)
    walk(r["reports"])
    return [b for b in out if b]


# web-page furniture in BBC article text: video players, social embeds and their cookie notices,
# "Follow BBC ..." footers, bullet lists rendered as "• None ..."
NEWS_JUNK = re.compile(r"To play this video|This video can not be played|Follow BBC|content provided by|"
                       r"cookie policy|accept and continue|• None|^Watch:|^Listen on|^Related topics|"
                       r"^Get in touch|^Sign up for", re.I)


def news_docs(path, tok):
    arts = [json.loads(l) for l in open(path)]
    keep = []
    for x in sorted(arts, key=lambda x: (str(x["published_date"]), x["link"] or "")):
        c = x["content"] or ""
        if c.count("\n\n") < 5 or not (250 <= len(c.split()) <= 1500):
            continue
        title = re.sub(r"\s*-\s*BBC (News|Sport)\s*$", "", tidy(x["title"] or ""))
        if not title or re.search(r"\b(live|watch|as it happened|in pictures|quiz)\b", title, re.I):
            continue
        c = re.sub(r",\s*external\b", "", c)              # BBC link marker ("The Times, external says")
        paras = [tidy(b) for b in re.split(r"\n\s*\n", c)]
        paras = [b for b in paras if not NEWS_JUNK.search(b)]
        paras = [b for b in paras if b and (len(b.split()) >= 25 or re.search(r'[.?!"”’]$', b))]
        if len(paras) >= 5:
            keep.append((x["link"], [title] + paras))
    docs, cur, tot = [], [], 0
    for link, bl in keep:                                     # ~10 consecutive articles per document
        cur.append((link, bl)); tot += sum(len(tok.encode(b, add_special_tokens=False).ids) + 2 for b in bl)
        if tot >= 1.15 * L:
            docs.append((cur[0][0].rsplit("/", 1)[-1], [b for _, bl2 in cur for b in bl2])); cur, tot = [], 0
    return docs


def code_units(t):
    """Blank-line blocks regrouped into top-level units: a block whose first line is indented (a
    function body broken by a blank line) belongs to the unit before it."""
    units = []
    for b in (b.strip("\n") for b in re.split(r"\n[ \t]*\n", t)):
        if not b.strip():
            continue
        if units and b[:1] in (" ", "\t", "}", ")", "]"):
            units[-1] += "\n\n" + b
        else:
            units.append(b)
    return units


def code_doc(s, tok):
    """Code: units are uneven (a class can be 500+ tokens), so instead of one per tenth take 10
    candidates evenly spaced through the document (50-400 tokens each)."""
    blocks = code_units(s["text"])
    text = "\n\n".join(blocks)
    btok = [len(tok.encode(b, add_special_tokens=False).ids) + 2 for b in blocks]
    cand = []
    for k, b in enumerate(blocks):
        t = split_target(b, tok, prose=False, pmin=50, pmax=400)
        if t and text.count(t[0]) == 1 and text.count(t[1][:120]) == 1:
            cand.append((k, t))
    out = []
    if len(cand) >= N_WIN:
        for i in range(N_WIN):
            k, (op, rest) = cand[round(i * (len(cand) - 1) / (N_WIN - 1))]
            out.append((i, op, rest, btok[k] - 2))
    return text, out, len(tok.encode(text, add_special_tokens=False).ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "longbenchv2" / "data.json"))
    ap.add_argument("--code-slices", default=str(ROOT / "contin" / "lb2_slices_8k.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "contin" / "contin_para8k.jsonl"))
    ap.add_argument("--preview", default=str(ROOT / "contin" / "preview_para"))
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--genres", default="fiction,nonfiction")
    ap.add_argument("--per-genre", type=int, default=10)
    ap.add_argument("--counts", default="", help="per-genre overrides, e.g. reports=9,news=8")
    ap.add_argument("--crs", default=str(ROOT / "contin" / "ext" / "crs_test.jsonl"))
    ap.add_argument("--bbc", default=str(ROOT / "contin" / "ext" / "bbc_2025-05_06.jsonl"))
    ap.add_argument("--survey", action="store_true", help="count usable documents per genre, write nothing")
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer) if Path(a.tokenizer).exists() else Tokenizer.from_pretrained(a.tokenizer)
    data = json.load(open(a.raw))
    for d in data:                      # document frequency of every lowercase word, for glued()
        for w in set(re.findall(r"\b[a-z]+\b", d["context"])):
            DF[w] = DF.get(w, 0) + 1
    genres = list(PROSE) + ["code"] if a.survey else a.genres.split(",")

    by = {}
    for g in genres:
        ok = []
        if g == "code":
            for s in (json.loads(x) for x in open(a.code_slices)):
                if s["genre"] != "code":
                    continue
                text, targets, n = code_doc(s, tok)
                if len(targets) >= N_WIN:
                    ok.append((s["lb2_id"], s["domain"], s["sub_domain"], text, targets, n))
        elif g == "reports":
            for r in sorted((json.loads(x) for x in open(a.crs)), key=lambda r: r["id"]):
                res = blocks_doc(crs_blocks(r), tok)
                if res and len(res[1]) >= N_WIN:
                    ok.append((r["id"], "CRS report", "GovReport (CRS)", *res))
        elif g == "news":
            for nid, bl in news_docs(a.bbc, tok):
                res = blocks_doc(bl, tok)
                if res and len(res[1]) >= N_WIN:
                    ok.append((nid, "BBC News 2025-05/06", "news digest", *res))
        else:
            if g in GENRE_IDS:
                by_id = {d["_id"]: d for d in data}
                docs = [by_id[i] for i in GENRE_IDS[g]]
            else:
                docs = list({d["context"]: d for d in data if d["sub_domain"] in PROSE[g]}.values())
            for d in docs:
                r = prose_doc(d, tok)
                if r and len(r[1]) >= N_WIN:
                    ok.append((d["_id"], d["domain"], d["sub_domain"], *r))
        ok.sort(key=lambda x: x[0])
        print(f"{g}: usable documents {len(ok)}")
        by[g] = ok
    if a.survey:
        return

    rows = []
    want = {g: a.per_genre for g in by}
    want.update({k: int(v) for k, v in (x.split("=") for x in a.counts.split(",") if x)})
    picked = {}
    for g, v in by.items():
        if g in PINNED:
            have = {x[0]: x for x in v}
            missing = [i for i in PINNED[g] if i not in have]
            if missing:
                raise SystemExit(f"{g}: pinned documents no longer usable: {missing}")
            picked[g] = [have[i] for i in PINNED[g]]
        else:
            picked[g] = random.Random(0).sample(v, want[g]) if len(v) > want[g] else v
    lists = [[(g, r) for r in v] for g, v in picked.items()]       # round-robin over genres, nothing dropped
    order = [l[k] for k in range(max(map(len, lists))) for l in lists if k < len(l)]
    for i, (g, (lid, dom, sub, text, targets, n)) in enumerate(order):
        sid = f"{g}_{lid}"
        qs = [{
            "qid": f"{sid}_w{d}", "qtype": "continue",
            "question": QUESTION.format(prefix=op), "answer": [rest], "score_candidates": [],
            "answer_format": ANSWER_FORMAT.format(tail=" ".join(op.split()[-8:])), "max_new_tokens": MAX_NEW,
            "prefix": op, "window": d, "para_tokens": pt,
            "gold_tokens": len(tok.encode(rest, add_special_tokens=False).ids),
        } for d, op, rest, pt in targets]
        rows.append({"doc_index": i, "slice_id": sid, "genre": g, "lb2_id": lid, "domain": dom, "sub_domain": sub,
                     "ctx_tokens": n, "context": text, "forced_answer_suffix": ANSWER_SUFFIX, "questions": qs})
    out = Path(a.out)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    nq = sum(len(r["questions"]) for r in rows)
    print(f"wrote {len(rows)} documents, {nq} paragraphs -> {out}")

    pv = Path(a.preview)
    for old in pv.glob("*/*.txt"):
        old.unlink()
    for r in rows:
        t = r["context"]
        for q in r["questions"]:   # mark targets: >>> opening ||| rest <<<
            t = t.replace(q["prefix"] + " " + q["answer"][0], f">>>[w{q['window']}] {q['prefix']} ||| {q['answer'][0]} <<<", 1) \
                if (q["prefix"] + " " + q["answer"][0]) in t else \
                t.replace(q["prefix"], f">>>[w{q['window']}] {q['prefix']} |||", 1)
        p = pv / r["genre"] / f"{r['slice_id']}.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# {r['slice_id']}  {r['domain']} / {r['sub_domain']}  {r['ctx_tokens']} tokens, "
                     f"{len(r['questions'])} targets (>>> opening ||| rest <<<)\n{'#' * 80}\n\n" + t)
    print(f"wrote previews -> {pv}/<genre>/")


if __name__ == "__main__":
    main()
