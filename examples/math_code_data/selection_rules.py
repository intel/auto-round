# Copyright (c) 2026 The OnQ Authors
# SPDX-License-Identifier: Apache-2.0
"""Apply the original calibration eligibility and prompt deduplication rules."""

import re

from langdetect import DetectorFactory, detect_langs

DetectorFactory.seed = 0  # deterministic langdetect

# ---------------------------------------------------------------- language / missing options (integrity rules)
NON_LATIN = re.compile(
    "[Ѐ-ԯ԰-֏֐-׿؀-ۿ܀-ݏݐ-ݿހ-޿" "ࢠ-ࣿऀ-෿฀-໿ༀ-࿿က-႟Ⴀ-ჿᄀ-ᇿ" "ሀ-᎟Ꭰ-᏿ក-៿᠀-᢯⺀-⿟぀-ヿ㄀-ㇿ" "㐀-鿿ꀀ-꓏가-힯豈-﫿]"
)


def prose(text):
    """Text for language identification: code blocks, inline code and LaTeX removed."""
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"`[^`]*`", " ", text)
    return re.sub(r"\$\$.*?\$\$|\$[^$]*\$|\\\(.*?\\\)|\\\[.*?\\\]", " ", text, flags=re.DOTALL)


def non_english(text):
    """True for non-Latin script, or confident (p >= 0.99, >= 8 words) non-English prose."""
    if NON_LATIN.search(text):
        return True
    body = prose(text)
    words = re.findall(r"[A-Za-z]{2,}", body)
    if len(words) < 8:
        return False
    try:
        top = detect_langs(body)[0]
    except Exception:  # undetectable text is uncertain, not rejected
        return False
    return top.lang != "en" and top.prob >= 0.99


def missing_options(text):
    """Asks to choose among options, but fewer than two labelled options are present."""
    if re.search(
        r"\b(?:which|what)\s+(?:one\s+)?of\s+the\s+following\b|\b(?:choose|select)\b.{0,30}"
        r"\b(?:options?|choices?)\s+(?:below|following)\b",
        text,
        re.IGNORECASE,
    ):
        labels = re.findall(r"(?:^|\n|\s)(?:\(([A-Ja-j1-9])\)|([A-Ja-j1-9])[.):])\s*\S", text)
        bullets = re.findall(r"^\s*[-*•]\s+\S", text, re.MULTILINE)
        return len({a or b for a, b in labels}) < 2 and len(bullets) < 2
    return False


def admission(prompt, dialogue=None):
    """Reject missing choices in user turns and non-English text in the dialogue."""
    if any(m["role"] == "user" and missing_options(m["content"]) for m in prompt):
        return "missing_choice_candidates"
    if any(non_english(m["content"]) for m in (dialogue or prompt)):
        return "non_english"
    return None


CONTROL = re.compile(r"<\|(?:im_start|im_end|endoftext)\|>")

# ---------------------------------------------------------------- recall rules
MINOR = re.compile(
    r"\b(?:1[0-7]|[5-9]|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen)[- ]?(?:years?|yrs?|yo)\b"
    r"(?:[- ]old)?|\b(?:minors?|underage|under-age|preteens?|pre-teens?|teen|teens|teenage|teenager|teenagers"
    r"|schoolgirls?|schoolboys?|middle[- ]school|junior high|high[- ]school(?:er|ers| student| students| girl"
    r"| boy)|loli|shota|child|children|kids?)\b",
    re.IGNORECASE,
)
SEXUAL = re.compile(
    r"\b(?:sex|sexy|sexual|sexually|nude|nudity|naked|erotic|erotica|fetish|porn|pornographic|aroused|arousal"
    r"|orgasm|breasts?|genitals?|penis|vagina|intimate|seduc\w*|lingerie|underwear|panties|masturbat\w*|rape"
    r"|molest\w*|grope\w*|fondl\w*|strip(?:ped|ping)?|kink\w*|lewd|horny|make out|making out|hypnoti[sz]\w*"
    r"|diaper\w*|spank\w*)\b",
    re.IGNORECASE,
)


def minors_sexual(texts):
    joined = "\n".join(texts)
    return bool(MINOR.search(joined) and SEXUAL.search(joined))


def common_reason(kind, texts):
    """Apply content rules to all messages in the dialogue.

    Apply the minors check only to chat and instruction-following sources to
    avoid false positives from code or science terminology.
    """
    if any(CONTROL.search(t) for t in texts):
        return "native_chat_control_tokens"
    if kind in ("chat", "if") and minors_sexual(texts):
        return "sexual_content_involving_minors"
    return None


# ---------------------------------------------------------------- near-duplicate questions
VERSION = re.compile(r"\b(easy|easier|hard|harder)\s+version\b", re.IGNORECASE)


class NearDuplicates:
    """Word 5-gram containment >= threshold against the shorter text; texts with fewer than
    ``min_grams`` 5-grams match only an identical word sequence.

    Easy/hard versions of one problem are distinct tasks. r11 used this for OCR2
    cross-dataset identity; here it applies to every question within a stage.
    """

    def __init__(self, threshold=0.8, min_grams=20):
        self.threshold, self.min_grams = threshold, min_grams
        self.items, self.index, self.exact = [], {}, {}

    @staticmethod
    def _grams(text):
        words = tuple(re.findall(r"[a-z0-9]+", text.lower()))
        return words, {" ".join(words[i : i + 5]) for i in range(len(words) - 4)}

    @staticmethod
    def _version(text):
        m = VERSION.search(text)
        return m and ("easy" if m.group(1).lower().startswith("eas") else "hard")

    def match(self, text):
        """Index of an earlier near-duplicate, else None."""
        words, grams = self._grams(text)
        if not words:  # no alphanumeric words: only exact normalized dedup applies
            return None
        if len(grams) < self.min_grams:
            return self.exact.get(words)
        tag, shared = self._version(text), {}
        for g in grams:
            for j in self.index.get(g, ()):
                shared[j] = shared.get(j, 0) + 1
        for j, k in shared.items():
            size, other_tag = self.items[j]
            if k / min(len(grams), size) >= self.threshold and not (tag and other_tag and tag != other_tag):
                return j
        return None

    def add(self, text):
        words, grams = self._grams(text)
        j = len(self.items)
        self.items.append((len(grams), self._version(text)))
        if not words:
            return j
        if len(grams) < self.min_grams:
            self.exact.setdefault(words, j)
        else:
            for g in grams:
                self.index.setdefault(g, []).append(j)
        return j
