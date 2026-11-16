"""Cut one ~8k-token slice per LongBench v2 document for the document-reconstruction test.

    python experiments/make_lb2_slices.py            # needs the `tokenizers` package

Genres: Academic (single-document entries), Legal (single + multi-document), Code repo QA.
A slice starts at a random point in the document's main body and runs for just under 8,192
tokens, starting and ending on a clean break:
  prose  a blank-line paragraph break after a full sentence, else a line break after a full
         sentence; the next line must start with a capital, digit, quote or bracket
  code   a blank line followed by a top-level (unindented) line to start; a blank line to end
Main body = from 5% into the document up to the first References / Bibliography / Notes / Index
heading past 30% of it (books put Notes before the Index). Prose slices may not contain such a
heading (per-chapter reference lists). Code slices must be mostly code (not JSON data or Chinese
text). Every choice is seeded by the LongBench id, so the build is deterministic.

Academic/Legal documents are cleaned BEFORE slicing (clean_prose): running page headers/footers and
lone page numbers are removed, PDF line wrapping is undone and hyphen-split words rejoined (unwrap), so char_start/char_end/doc_chars refer to the cleaned document. Prose
slices containing a figure/table dump or an unheaded reference list are rejected and re-drawn (junk).
Kept as-is: real tables, footnotes, headings and list items on their own lines, and all code.

Inputs : official/data/longbenchv2/data.json   (downloaded if missing; 465 MB; gitignored)
Outputs: official/data/contin/lb2_slices_8k.jsonl
         official/data/contin/preview/<genre>/<slice_id>.txt   (one readable file per slice; gitignored)
"""
import argparse
import unicodedata
import bisect
import hashlib
import json
import random
import re
import urllib.request
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent / "official" / "data"
URL = "https://huggingface.co/datasets/zai-org/LongBench-v2/resolve/main/data.json"
L, LMIN = 8192, 7680
GENRES = [  # genre, LongBench sub_domain, domain filter (None = any), how many to keep (None = all)
    ("academic", "Academic", "Single-Document QA", 30),
    ("legal", "Legal", None, None),
    ("code", "Code repo QA", None, 30),
]
REF = re.compile(r'(?m)^\s*(\\section\*?\{)?(References|REFERENCES|Bibliography|BIBLIOGRAPHY|Works Cited|Index|INDEX)\b'
                 r'|^\s*(Notes|NOTES|Endnotes|ENDNOTES)\s*$')
SENT = r'[.?!]["”’)\]]?[ \t]*'


YEAR = re.compile(r'\((19|20)\d{2}[a-z]?\)|\b(19|20)\d{2}[a-z]?\)\.|, (19|20)\d{2}\.\s*$', re.M)
PAGENUM = re.compile(r'\s*(\d{1,4}|[ivxlc]{1,6}|[-–—]\s*\d{1,4}\s*[-–—])\s*')
KEEP_REPEATS = ('\\', '|', '#', 'Id.', 'See ', 'Ibid',   # LaTeX, tables, Markdown, legal cross-references
                'Article', 'ARTICLE', 'Section', 'SECTION', '§', 'Table', 'TABLE', 'Figure', 'FIGURE', 'Fig.',
                'Rule', 'Lemma', 'Theorem', 'Proof', 'Definition',
                'Step', 'Example', 'Algorithm', 'Equation')   # real structure that recurs with new numbers
CTRL = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f]')
LIG = re.compile(r'[\ufb00-\ufb06]')
B64 = re.compile(r'<latexit|[A-Za-z0-9+/]{40,}={0,2}')
SECTION_WORDS = {'introduction', 'conclusion', 'conclusions', 'method', 'methods', 'methodology', 'related work',
                 'background', 'discussion', 'results', 'abstract', 'summary', 'overview', 'prompt:', 'answer:',
                 'question:', 'references', 'acknowledgments', 'acknowledgements', 'appendix', 'organization'}


def clean_prose(c, debug=False):
    """Strip PDF clutter from a whole academic/legal document before slicing. Control characters become
    spaces and ligatures (ﬁ ﬂ) plain letters; then
    running headers/footers = a line of 6-150 chars with >= 4 letters, not a structural label (Article,
    Table, ...; see KEEP_REPEATS / SECTION_WORDS), that recurs >= 3 times in the document once digits
    are masked (so "ACM Trans. Graph., Vol. 39 ... 148:12" with changing page numbers counts as one)
    AND recurs about once per page through the document (repeats < 300 chars apart count once): median gap >= 700 chars,
    10th-percentile gap >= 300, spread over >= 25% of the document, and at least one occurrence per ~8,000 chars of that spread.
    Table rows ("Act A1234", "In force") repeat close together and are kept.
    lone page numbers = a number-only line with long text lines on both sides. Returns (text, n_hdr, n_num)."""
    c = CTRL.sub(' ', c)                                     # e.g. \x01 used in place of spaces
    c = LIG.sub(lambda m: unicodedata.normalize('NFKC', m.group()), c)   # ﬁ -> fi, ﬂ -> fl
    lines = c.split("\n")
    norm = lambda s: re.sub(r'\d+', '#', s.strip())
    # >= 4 ASCII letters: number-only lines (table cells, equation numbers) are never headers
    ok = lambda s: (6 <= len(s) <= 150 and not s.startswith(KEEP_REPEATS) and s.lower() not in SECTION_WORDS
                    and sum(ch.isascii() and ch.isalpha() for ch in s) >= 4)
    where, pos = {}, 0
    for l in lines:
        s = l.strip()
        if ok(s):
            where.setdefault(norm(s), []).append(pos)
        pos += len(l) + 1
    hdr = set()
    for k, ps in where.items():
        # a header printed twice at one page top counts once: merge occurrences < 300 chars apart
        pages = [p for i, p in enumerate(ps) if i == 0 or p - ps[i - 1] >= 300]
        if len(pages) >= 3:
            gaps = sorted(b - a for a, b in zip(pages, pages[1:]))
            span = pages[-1] - pages[0]
            # page furniture runs through the document about once per page; repeated table labels
            # ("Adjusted R2", "Guest is African American") cluster in a few places
            if (gaps[len(gaps) // 2] >= 700 and gaps[len(gaps) // 10] >= 300 and span >= 0.25 * len(c)
                    and len(pages) >= span / 8000):
                hdr.add(k)
    removed = {}                                   # original line index -> why it was dropped
    for i, l in enumerate(lines):
        s = l.strip()
        if s and ok(s) and norm(s) in hdr:
            removed[i] = "header"
    keep = [i for i in range(len(lines)) if i not in removed]
    nonempty = [i for i in keep if lines[i].strip()]
    for a, i, b in zip(nonempty, nonempty[1:], nonempty[2:]):
        if PAGENUM.fullmatch(lines[i]) and len(lines[a].strip()) > 30 and len(lines[b].strip()) > 30:
            removed[i] = "page number"
    # rebuild, collapsing runs of blank lines left behind; orig[k] = original index of output line k
    out, orig, blank_run = [], [], 0
    for i, l in enumerate(lines):
        if i in removed:
            continue
        blank_run = blank_run + 1 if not l.strip() else 0
        if blank_run > 1:
            continue
        out.append(l)
        orig.append(i)
    n_hdr = sum(v == "header" for v in removed.values())
    if debug:
        return "\n".join(out), n_hdr, len(removed) - n_hdr, removed, orig, lines
    return "\n".join(out), n_hdr, len(removed) - n_hdr


LISTSTART = re.compile(r'\s*([•▪●◦*–-]\s|\(?\d{1,3}[.)]\s|\([a-zA-Z]{1,4}\)\s|[a-z]\)\s|(Table|Figure|Fig\.|TABLE|FIGURE)\s)')
SENT_END = re.compile(r'[.?!:]["”’)\]]?\s*$')


def unwrap(c):
    """Undo PDF hard wrapping in a cleaned academic/legal document. Returns (text, n_joins, n_dehyphenated).
    Only documents whose lines look wrapped (90th-percentile line length <= 150 chars) are touched; web text
    with one paragraph per line is returned as is. Column width W = 75th percentile of lines >= 30 chars.
    Line i is joined to the line right after it when i is a full-width line (>= 0.6 W), is not mostly
    digits (table rows), the next line does not open a list item or caption, and i is not a shorter line
    ending a sentence (< 0.85 W and ending in . ? ! :), which is how a paragraph ends without a blank line.
    A word split by a line-end hyphen ("candi-" + "dates") is rejoined without the hyphen unless the
    hyphenated form, and not the joined one, appears elsewhere in the document ("well-known")."""
    lines = c.split("\n")
    lens = sorted(len(l.strip()) for l in lines if l.strip())
    if not lens or lens[int(0.9 * (len(lens) - 1))] > 150:
        return c, 0, 0
    wide = sorted(x for x in lens if x >= 30) or lens
    W = wide[int(0.75 * (len(wide) - 1))]
    vocab = set(re.findall(r"[a-z]+(?:-[a-z]+)*", c.lower()))
    out, joins, dehy = [], 0, 0
    for l in lines:
        s = l.strip()
        prev = out[-1].rstrip() if out else ""
        p = prev.strip()
        can = (p and s and len(p) >= 0.6 * W
               and sum(ch.isdigit() for ch in p) < 0.3 * len(p)
               and not LISTSTART.match(l)
               and not (SENT_END.search(p) and len(p) < 0.85 * W))
        if not can:
            out.append(l)
            continue
        joins += 1
        m = re.search(r"([A-Za-z]+)-$", prev)
        n = re.match(r"([a-z]+)", s)
        if m and n and not prev.endswith("--"):
            whole, hyph = (m.group(1) + n.group(1)).lower(), (m.group(1) + "-" + n.group(1)).lower()
            if hyph in vocab and whole not in vocab:
                out[-1] = prev + s                    # keep a real compound's hyphen
            else:
                out[-1] = prev[:-1] + s               # rejoin a split word
                dehy += 1
        else:
            out[-1] = prev + " " + s
    return "\n".join(out), joins, dehy


def junk(t):
    """Why a prose slice is unusable, or None: a figure/table dump (40+ consecutive lines of <= 12 chars)
    or a reference list without a heading (>= 14 year-citations within ~1k tokens)."""
    run = best = 0
    for l in t.split("\n"):
        if not l.strip():
            continue
        run = run + 1 if len(l.strip()) <= 12 else 0
        best = max(best, run)
    if best >= 40:
        return "figure/table dump"
    if len(B64.findall(t)) >= 3:
        return "embedded image data (base64 / latexit)"
    pos = [m.start() for m in YEAR.finditer(t)]
    j = 0
    for i in range(len(pos)):
        while pos[i] - pos[j] > 4000:
            j += 1
        if i - j + 1 >= 14:
            return "reference list"
    return None


def flags(t):
    lines = [l for l in t.split("\n") if l.strip()]
    n = max(1, len(lines))
    return dict(
        cjk=sum('一' <= ch <= '鿿' for ch in t) / max(1, len(t)),
        code=sum(bool(re.search(r'(^\s{4,}\S)|[{};]\s*$|\bdef |\bimport |\breturn\b|self\.|=>|\bfunction\b', l))
                 for l in lines) / n,
        json=sum(bool(re.match(r'\s*"[\w ]+"\s*:', l)) for l in lines) / n,
    )


def bounds(text, code):
    """(preferred, fallback) break positions: character offsets where a slice may start or end."""
    if code:
        para = [m.end() for m in re.finditer(r'\n[ \t]*\n(?=[A-Za-z@#"\'])', text)]
        soft = [m.end() for m in re.finditer(r'\n[ \t]*\n', text)]
        return para, soft
    para = [m.end() for m in re.finditer(SENT + r'\n[ \t]*\n\s*(?=[A-Z0-9"“‘(\[§])', text)]
    soft = [m.end() for m in re.finditer(SENT + r'\n\s*(?=[A-Z0-9"“‘(\[§])', text)]
    return para, soft


def cut(doc, genre, rng, tok):
    code = genre == "code"
    c, n_hdr, n_num = (doc['context'], 0, 0) if code else clean_prose(doc['context'])
    c, n_join, n_dehy = (c, 0, 0) if code else unwrap(c)
    lo, hi = int(0.05 * len(c)), len(c)
    if not code:
        m = [x.start() for x in REF.finditer(c) if x.start() > 0.3 * len(c)]
        if m:
            hi = m[0]
    body = c[lo:hi]
    para, soft = bounds(body, code)
    starts = para if len(para) >= 20 else sorted(set(para) | set(soft))
    para_set = set(para)
    for _ in range(60):
        cand = [s for s in starts if len(body) - s > 30000] or [0]
        s = rng.choice(cand)
        seg = body[s:s + 60000]
        enc = tok.encode(seg, add_special_tokens=False)
        if len(enc.ids) < LMIN:
            continue
        limit = enc.offsets[min(L, len(enc.ids)) - 1][1]
        p2, s2 = bounds(seg, code)
        endp = [e for e in p2 if e <= limit]
        ends = [e for e in s2 if e <= limit]
        e, end_on = (endp[-1] if endp else 0), "paragraph"
        if not endp or len(tok.encode(seg[:e], add_special_tokens=False).ids) < LMIN:
            e, end_on = (ends[-1] if ends else limit), "sentence/line"
        text = seg[:e]
        n = len(tok.encode(text, add_special_tokens=False).ids)
        if n < LMIN or n > L:
            continue
        f = flags(text)
        if code and (f['code'] < 0.4 or f['json'] > 0.3 or f['cjk'] > 0.02):
            continue
        if not code and (f['cjk'] > 0.02 or REF.search(text) or junk(text)):
            continue
        return dict(text=text, tokens=n, char_start=lo + s, char_end=lo + s + e, doc_chars=len(c),
                    doc_removed_header_lines=n_hdr, doc_removed_page_numbers=n_num,
                    doc_unwrapped_lines=n_join, doc_rejoined_words=n_dehy,
                    start_frac=round((lo + s) / len(c), 3),
                    start_on="paragraph" if (s == 0 or s in para_set) else "sentence/line", end_on=end_on,
                    body_end_frac=round(hi / len(c), 3), **{k: round(v, 3) for k, v in f.items()})
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "longbenchv2" / "data.json"))
    ap.add_argument("--out", default=str(ROOT / "contin" / "lb2_slices_8k.jsonl"))
    ap.add_argument("--preview", default=str(ROOT / "contin" / "preview"))
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-4B-Instruct-2507")
    a = ap.parse_args()

    raw = Path(a.raw)
    if not raw.exists():
        raw.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {URL} -> {raw}")
        urllib.request.urlretrieve(URL, raw)
    data = json.load(open(raw))
    tok = Tokenizer.from_file(a.tokenizer) if Path(a.tokenizer).exists() else Tokenizer.from_pretrained(a.tokenizer)

    rows = []
    for genre, sub, dom, k in GENRES:
        docs = list({d['context']: d for d in data
                     if d['sub_domain'] == sub and (dom is None or d['domain'] == dom)}.values())
        ok = []
        for d in docs:
            rng = random.Random(int(hashlib.md5(d['_id'].encode()).hexdigest(), 16) % 2**32)
            r = cut(d, genre, rng, tok)
            if r:
                ok.append((d, r))
        pick = random.Random(0).sample(ok, k) if k and len(ok) > k else ok
        print(f"{genre}: documents {len(docs)}, sliceable {len(ok)}, kept {len(pick)}")
        for d, r in pick:
            rows.append(dict(slice_id=f"{genre}_{d['_id']}", genre=genre, lb2_id=d['_id'], domain=d['domain'],
                             sub_domain=d['sub_domain'], lb2_length=d['length'], **r))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} slices -> {out}")

    pv = Path(a.preview)
    for old in pv.glob("*/*.txt"):   # slice ids can change between builds; drop stale previews
        old.unlink()
    for r in rows:
        p = pv / r['genre'] / f"{r['slice_id']}.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        head = (f"# {r['slice_id']}\n# LongBench v2: {r['domain']} / {r['sub_domain']} (length tag: {r['lb2_length']})\n"
                f"# {r['tokens']} tokens, characters {r['char_start']:,}-{r['char_end']:,} of {r['doc_chars']:,} "
                f"(starts {r['start_frac']:.0%} into the document)\n# starts on a {r['start_on']} break, "
                f"ends on a {r['end_on']} break\n# cleaning (whole document): removed {r['doc_removed_header_lines']} "
                f"header/footer lines, {r['doc_removed_page_numbers']} page numbers; "
                f"unwrapped {r['doc_unwrapped_lines']} line breaks, rejoined {r['doc_rejoined_words']} hyphen-split words\n{'#' * 80}\n\n")
        p.write_text(head + r['text'])
    print(f"wrote previews -> {pv}/<genre>/")


if __name__ == "__main__":
    main()
