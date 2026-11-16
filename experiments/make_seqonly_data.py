"""Sequences-only reconstruction data (2026-11-12): every paragraph of a document is a sequence paragraph.

    python experiments/make_seqonly_data.py          # add2 + mul2

Follow-up to contin_seq8k (make_seq_data.py), where only 5 of ~60 paragraphs per document were sequences.
Here a document is nothing but sequence paragraphs (~65, ~8k tokens), separated by blank lines:
  opening   a lead sentence with a name ("Marta Velez's logbook records a series of readings."); every first
            and every last name occurs once per document, so the name alone identifies the paragraph; the
            opening never contains the rule
  rest      the rule in words, then 20 numbers ("It starts at 97, and each figure after that is the previous
            one times 8, plus 9, keeping only the last two digits: 97, 85, 89, ..."); every paragraph of a
            document has its own operation (add c, or times m plus c), see OPS
20 paragraphs per document are asked (windows 0-19, evenly spaced, offset per document). Asked paragraphs
alternate add / multiply by window and document (10 + 10 per document, every window position gets both steps);
the other paragraphs alternate too. Question, hint and answer format are those of contin_seq8k, except that
the answer format quotes the whole opening (lead templates repeat within a document, the names do not).

Scoring: experiments/score_seq.py (longest comma-run of integers, LCS / 20; perfect = all 20 in order).

Output: official/data/contin/contin_seqonly8k.jsonl (contin schema; per question kind='seq', step, m, c, mod, seq)
        official/data/contin/preview_seqonly/<slice_id>.txt
"""
import argparse
import json
import random
import sys
from pathlib import Path

from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_seq_data import QUESTION, ANSWER_FORMAT, RULES, seq_paragraph  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "official" / "data"
N_ASK = 20
L, MOD = 20, 100


def _starts(m, c):
    """Starts 10-99 whose 20 numbers (x -> x*m + c mod 100) do not repeat."""
    out = []
    for x in range(10, MOD):
        s = [x]
        for _ in range(L - 1):
            s.append((s[-1] * m + c) % MOD)
        if len(set(s)) == L:
            out.append(x)
    return out


# Every paragraph of a document gets its own operation, so no two lists in a document run through the same
# numbers. seq_calib's ranges (add c 3-9: 7 operations; mul m 3-9, c 1-9: 31 valid) are too few for ~33 per
# document, so the constants are wider here: add c 3-49 (42 operations), mul m 3-9, c 1-19 (64 valid, m in 3/6/8/9).
OPS = {"add2": {(1, c): _starts(1, c) for c in range(3, 50)},
       "mul2": {(m, c): _starts(m, c) for m in range(3, 10) for c in range(1, 20)}}
OPS = {k: {op: st for op, st in v.items() if st} for k, v in OPS.items()}
STEPS = tuple(OPS)


def make(step, rng, used):
    m, c = rng.choice(sorted(op for op in OPS[step] if op not in used))
    used.add((m, c))
    x = rng.choice(OPS[step][(m, c)])
    seq = [x]
    for _ in range(L - 1):
        seq.append((seq[-1] * m + c) % MOD)
    return dict(step=step, m=m, c=c, mod=MOD, seq=seq)
FIRST = ["Marta", "Tomas", "Ingrid", "Kofi", "Lena", "Rafael", "Yuki", "Anders", "Priya", "Dmitri", "Noor",
         "Elias", "Greta", "Mateo", "Hana", "Oskar", "Leila", "Bruno", "Sanna", "Idris", "Clara", "Viktor",
         "Amara", "Felix", "Rosa", "Kenji", "Ilse", "Marco", "Zara", "Henrik", "Aino", "Bilal", "Chiara",
         "Dario", "Esme", "Farid", "Gaia", "Hugo", "Imke", "Jonas", "Kaveh", "Liesel", "Milan", "Nadia", "Otto",
         "Paola", "Quentin", "Rhea", "Soren", "Talia", "Umar", "Vera", "Wim", "Ximena", "Yara", "Zoltan",
         "Agnes", "Basil", "Celia", "Dorian", "Elif", "Florin", "Greer", "Hector", "Iris", "Jasper", "Kira",
         "Lorenzo", "Mira", "Nils", "Odile", "Pavel", "Rina", "Stellan", "Tova", "Ugo", "Valeria", "Wanda",
         "Yusuf", "Zeno"]
LAST = ["Velez", "Lindqvist", "Okafor", "Brandt", "Moreau", "Takeda", "Novak", "Haddad", "Sorensen", "Castillo",
        "Ivanova", "Mensah", "Kowalski", "Ferreira", "Nakamura", "Albrecht", "Rahman", "Dufour", "Kaplan",
        "Petrov", "Aguilar", "Holm", "Banerjee", "Vogel", "Serrano", "Lund", "Abara", "Quint", "Marsh",
        "Toivonen", "Achebe", "Bergstrom", "Cardoso", "Delacroix", "Eriksen", "Falk", "Gallo", "Hartmann",
        "Iwata", "Jaramillo", "Kessler", "Lozano", "Mbeki", "Nordin", "Orsini", "Pajari", "Quiroga", "Rosen",
        "Salo", "Tamura", "Ueda", "Vasquez", "Wexler", "Yilmaz", "Zielinski", "Arndt", "Barros", "Cerny",
        "Dvorak", "Esposito", "Fonseca", "Grimaldi", "Hoang", "Ilic", "Jensen", "Karlsson", "Laine", "Madsen",
        "Nyberg", "Osei", "Pereira", "Ruiz", "Sato", "Tran", "Urquhart", "Varga", "Weiss", "Yamada", "Yoon",
        "Zamora"]
LEADS = [("{N}'s logbook records a series of readings.", "reading"),
         ("The ledger kept by {N} lists a run of numbers.", "number"),
         ("{N} wrote down a sequence of counts in a small notebook.", "count"),
         ("A page among {N}'s papers holds a column of figures.", "figure"),
         ("{N} kept a tally of codes on a single sheet.", "code"),
         ("{N}'s diary ends with a list of entries.", "entry"),
         ("A card on {N}'s desk shows a row of values.", "value"),
         ("{N} copied a string of terms onto the back of an envelope.", "term"),
         ("A notebook belonging to {N} contains a list of scores.", "score"),
         ("{N} chalked a line of marks on the workshop wall.", "mark")]


def build(i, n, steps, ntok):
    """Document i with n paragraphs. Returns (context, questions)."""
    rng = random.Random(1000 * i + n)
    first, last = rng.sample(FIRST, n), rng.sample(LAST, n)
    u = ((7 * i) % 20 + 0.5) / 20                      # window offset, varies by document
    ask = [int((j + u) * n / N_ASK) for j in range(N_ASK)]
    assert len(set(ask)) == N_ASK and ask[-1] < n, (i, n, ask)
    pos2win = {p: j for j, p in enumerate(ask)}
    paras, qs, used, k_other = [], [], set(), 0
    for p in range(n):
        if p in pos2win:
            step = steps[(i + pos2win[p]) % len(steps)]
        else:
            step = steps[(i + k_other) % len(steps)]
            k_other += 1
        s = make(step, rng, used)
        lead_t, noun = LEADS[(i + p) % len(LEADS)]
        lead, rest = seq_paragraph(s, lead_t.format(N=f"{first[p]} {last[p]}"), noun,
                                   RULES[(i + 2 * p) % len(RULES)])
        paras.append(lead + " " + rest)
        if p in pos2win:
            j = pos2win[p]
            qs.append(dict(qid=f"seqonly_{i:02d}_w{j}", qtype="continue", question=QUESTION.format(prefix=lead),
                           answer=[rest], score_candidates=[], answer_format=ANSWER_FORMAT.format(tail=lead),
                           max_new_tokens=400, prefix=lead, window=j, para_index=p,
                           para_tokens=ntok(lead + " " + rest), gold_tokens=ntok(rest),
                           kind="seq", step=step, m=s["m"], c=s["c"], mod=s["mod"], seq=s["seq"]))
    text = "\n\n".join(paras)
    for q in qs:
        assert text.count(q["prefix"]) == 1 and text.count(q["answer"][0]) == 1, q["qid"]
        assert text.count(q["prefix"] + " " + q["answer"][0]) == 1, q["qid"]
    return text, qs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "contin" / "contin_seqonly8k.jsonl"))
    ap.add_argument("--preview", default=str(ROOT / "contin" / "preview_seqonly"))
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--steps", default="add2,mul2", help="comma-separated, from OPS")
    ap.add_argument("--docs", type=int, default=30)
    ap.add_argument("--lo", type=int, default=7900, help="context tokens: smallest n with lo <= tokens <= hi")
    ap.add_argument("--hi", type=int, default=8100)
    a = ap.parse_args()
    steps = a.steps.split(",")
    assert all(s in STEPS for s in steps), steps
    assert len(FIRST) == len(set(FIRST)) == len(LAST) == len(set(LAST)) == 80 and not set(FIRST) & set(LAST)
    tok = Tokenizer.from_file(a.tokenizer) if Path(a.tokenizer).exists() else Tokenizer.from_pretrained(a.tokenizer)
    ntok = lambda t: len(tok.encode(t, add_special_tokens=False).ids)
    rows = []
    for i in range(a.docs):
        for n in range(40, len(FIRST) + 1):
            text, qs = build(i, n, steps, ntok)
            t = ntok(text)
            if t >= a.lo:
                break
        assert a.lo <= t <= a.hi, (i, n, t)
        rows.append(dict(doc_index=i, slice_id=f"seqonly_{i:02d}", genre="sequence", n_paragraphs=n,
                         ctx_tokens=t, context=text, forced_answer_suffix="\nContinuation:", questions=qs))
    out = Path(a.out)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    ct = [r["ctx_tokens"] for r in rows]
    npar = [r["n_paragraphs"] for r in rows]
    qs = [q for r in rows for q in r["questions"]]
    st = {s: sum(q["step"] == s for q in qs) for s in steps}
    print(f"wrote {len(rows)} documents, {len(qs)} windows {st} -> {out}\n"
          f"  context tokens {min(ct)}-{max(ct)}, paragraphs per document {min(npar)}-{max(npar)}")
    pv = Path(a.preview)
    pv.mkdir(parents=True, exist_ok=True)
    for old in pv.glob("*.txt"):
        old.unlink()
    for r in rows:
        t = r["context"]
        for q in r["questions"]:
            t = t.replace(q["prefix"] + " " + q["answer"][0],
                          f">>>[w{q['window']} {q['step']}] {q['prefix']} ||| {q['answer'][0]} <<<", 1)
        (pv / f"{r['slice_id']}.txt").write_text(
            f"# {r['slice_id']}  {r['ctx_tokens']} tokens, {r['n_paragraphs']} paragraphs (>>> opening ||| rest <<<)\n"
            f"{'#' * 80}\n\n" + t)
    print(f"wrote previews -> {pv}/")


if __name__ == "__main__":
    main()
