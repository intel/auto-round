# Copyright (c) 2026 The OnQ Authors
# SPDX-License-Identifier: Apache-2.0
"""Normalize and match near-duplicate benchmark questions."""

import collections
import difflib
import hashlib
import re

# ----------------------------------------------------------------------------- normalization
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
# LaTeX/formatting words that carry no content ("\frac{1}{2}" vs "1/2", "\le" vs "≤", "\dots" vs "...").
_DROP = frozenset(
    [
        "frac",
        "dfrac",
        "tfrac",
        "left",
        "right",
        "cdot",
        "cdots",
        "ldots",
        "dots",
        "text",
        "textbf",
        "textit",
        "mathrm",
        "mathbf",
        "mathit",
        "mathbb",
        "operatorname",
        "displaystyle",
        "quad",
        "qquad",
        "begin",
        "end",
        "align",
        "aligned",
        "array",
        "le",
        "leq",
        "ge",
        "geq",
        "ne",
        "neq",
        "times",
        "sqrt",
        "hspace",
        "vspace",
        "mbox",
        "boxed",
    ]
)


def tokens(text):
    """Lower-cased alphanumeric tokens with thousands separators and LaTeX formatting words removed."""
    return [t for t in re.findall(r"[a-z0-9]+", _THOUSANDS.sub("", text.casefold())) if t not in _DROP]


def _grams(toks, n):
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _h(s):
    return hashlib.blake2b(s.encode(), digest_size=8).digest()


# ----------------------------------------------------------------------------- decontamination
MATH_FAMILY = ("math", "gsm8k", "aime", "amc")
_MATH_SPAN = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]", re.DOTALL)


def numbers(text):
    return tuple(sorted(re.findall(r"\d+(?:\.\d+)?", _THOUSANDS.sub("", text))))


def formula_pieces(text):
    """Whitespace/brace-free pieces (>= 10 chars) of the LaTeX math spans, split at '=' and ','."""
    out = set()
    for m in _MATH_SPAN.finditer(text):
        span = next(g for g in m.groups() if g is not None)
        span = re.sub(r"\\(?:left|right|,|;|!|quad|displaystyle)|[\s{}]", "", span)
        out.update(p for p in re.split(r"[=,]|\\(?:le|ge|leq|geq|ne|neq)", span) if len(p) >= 10)
    return out


def containment(a, b):
    """Matched characters / length of the shorter of two normalized token strings."""
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    if not short:
        return 0.0
    sm = difflib.SequenceMatcher(None, short, long_, autojunk=False)
    return sum(m.size for m in sm.get_matching_blocks()) / len(short)


def paraphrase(a, b):
    """Similar-length texts that mostly align (same-numbers rule)."""
    if not a or not b or not 0.5 <= len(a) / len(b) <= 2:
        return False
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return sm.quick_ratio() >= 0.65 and sm.ratio() >= 0.65 and containment(a, b) >= 0.8


class EvalIndex:
    """Evaluation-set matcher complementary to the builders' exact/5-gram Index. A text matches an
    evaluation item if any of:

    * rare 8-grams (8-grams of normalized tokens found in <= 2 evaluation items, so shared
      boilerplate is ignored): >= 6 shared and >= 50% of the item's rare 8-grams, or >= 4 shared,
      >= 25% and normalized containment >= 0.8;
    * the same multiset of >= 2 numbers (thousands separators removed), length ratio within 0.5..2,
      edit ratio >= 0.65 and containment >= 0.8;
    * >= 2 shared LaTeX formula pieces of >= 10 characters that occur in <= 2 evaluation items
      (catches renamed variables, e.g. roots z_i vs alpha..delta of the same polynomials);
    * short math items (6..11 normalized tokens with a number) contained verbatim in a text at most
      3x as long.
    Thresholds were calibrated on 12 reviewer-confirmed paraphrases (all matched) and on the
    false positives of a heldout-rarity-only rule (boilerplate AIME/MATH openings, not matched).
    """

    N = 8

    def __init__(self, items):
        """items: iterable of (name, text); names ending in a MATH_FAMILY file prefix are math items."""
        docs = [(name, text, tokens(text)) for name, text in items]
        df, grams = collections.Counter(), []
        for _, _, toks in docs:
            g = {_h(x) for x in _grams(toks, self.N)}
            grams.append(g)
            df.update(g)
        piece_df = collections.Counter(p for _, text, _ in docs for p in formula_pieces(text))
        self.names = [name for name, _, _ in docs]
        self.joined = [" ".join(toks) for _, _, toks in docs]
        self.rare_count = []
        self.postings = collections.defaultdict(list)
        self.pieces = collections.defaultdict(list)
        self.by_numbers = collections.defaultdict(list)
        short = collections.defaultdict(dict)
        for i, ((name, text, toks), g) in enumerate(zip(docs, grams)):
            rare = [x for x in g if df[x] <= 2]
            self.rare_count.append(len(rare))
            for x in rare:
                self.postings[x].append(i)
            for p in formula_pieces(text):
                if piece_df[p] <= 2:
                    self.pieces[p].append(i)
            nums = numbers(text)
            if nums:
                self.by_numbers[nums].append(i)
            if name.rsplit("/", 1)[-1].startswith(MATH_FAMILY) and nums and 6 <= len(toks) < 12:
                short[len(toks)][_h(" ".join(toks))] = i
        self.short = dict(short)

    def match(self, text):
        """(reason, eval_name) if the text overlaps an evaluation item, else None."""
        toks = tokens(text)
        joined = " ".join(toks)
        hits = collections.Counter(i for g in {_h(g) for g in _grams(toks, self.N)} for i in self.postings.get(g, ()))
        for i, k in hits.items():
            frac = k / max(1, self.rare_count[i])
            if k >= 6 and frac >= 0.5:
                return "eval_rare_8gram", self.names[i]
            if k >= 4 and frac >= 0.25 and containment(joined, self.joined[i]) >= 0.8:
                return "eval_rare_8gram_paraphrase", self.names[i]
        nums = numbers(text)
        for i in self.by_numbers.get(nums, ()) if len(nums) >= 2 else ():
            if paraphrase(joined, self.joined[i]):
                return "eval_same_numbers_paraphrase", self.names[i]
        shared = collections.Counter(i for p in formula_pieces(text) for i in self.pieces.get(p, ()))
        for i, k in shared.items():
            if k >= 2:
                return "eval_shared_formulas", self.names[i]
        for n, table in self.short.items():
            if len(toks) <= 3 * n:
                for j in range(len(toks) - n + 1):
                    i = table.get(_h(" ".join(toks[j : j + n])))
                    if i is not None:
                        return "eval_short_math_contained", self.names[i]
        return None
