"""Text processing, generation 2.

Differences from textproc_gen1.py:

* More than one rule can apply to the same part of the input. The utterance is
  kept as a list of segments. When a rule rewrites a span, the segments involved
  are merged into one rewritten segment that remembers its original text. Later
  rules see the rewritten text (not the original), so for example a units rule
  can apply to the output of a numerals rule.
* Words carrying tags (e.g. 3|||ordinal) are final: later rules cannot match
  them (they are masked during matching), so a tagged word is never rewritten
  twice.
* Say-as elements are kept as-is: no rewrite rules and no number expansion are
  applied to them. They can be given either as token items of type "say-as"
  (input_type != "text"), or inline in a text input as
  <say-as interpret-as="...">...</say-as>.
* New rule types "acronym" and "abbrev" (see compile_rule_input below).
* Rule type "token" now matches the raw word (before number expansion), so it
  also applies when the word is followed by punctuation, e.g. "1994.".
* Placeholders such as {numeric} can be used in rule input regexps.
"""

import os
import sys
import json
import re
import bisect
import functools
from dataclasses import dataclass, asdict, field, fields
from xml.etree import ElementTree as et
from unicode_rbnf import RbnfEngine, FormatPurpose, FormatOptions
from typing import Final

parentdir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, parentdir)
from common import io, log

INT_RE: Final[re.Pattern] = re.compile("^[0-9]+$")
FLOAT_RE: Final[re.Pattern] = re.compile("^[0-9]+[.][0-9]+$")
ROMAN_RE: Final[re.Pattern] = re.compile("^[XIVMCLD]+$")
ROMAN_RE_EXCEPTION: Final[re.Pattern] = re.compile("^CC$")
YEAR_RE: Final[re.Pattern] = re.compile("^1[0-9]{3}$")
COMMA_FLOAT_RE: Final[re.Pattern] = re.compile("^[0-9]+[,][0-9]+$")

SOFT_HYPHEN: Final[str] = "\u00AD"
SPELLOUT_NUMBER: Final[str] = "spellout_number"
RULESET_TAG_PREFIX: Final[str] = "ruleset="
TAG_DELIM: Final[str] = "|||"

RULE_TYPES: Final[list] = ["token", "utterance", "acronym", "abbrev"]

# Placeholders that can be used in the input of any rule type
PLACEHOLDERS: Final[dict] = {
    "{numeric}": r"[0-9]+(?:[.,][0-9]+)*",
    "{int}": r"[0-9]+",
}

# Masks tagged words (already final) during matching. Private use character, not \w.
MASK_CHAR: Final[str] = "\uE000"
# Appended (for matching only) to a stretch of text that is followed by a say-as,
# phonemes or alias item, so that $ in a rule doesn't match there: that's not
# the end of the utterance.
NOT_END_SENTINEL: Final[str] = " " + MASK_CHAR

# <say-as ...>content</say-as> (group 2 = content), or self-closing <say-as .../> (group 2 = None)
SAY_AS_RE: Final[re.Pattern] = re.compile(r"<say-as\b([^>]*?)(?:/>|>(.*?)</say-as\s*>)", re.DOTALL | re.IGNORECASE)
SAY_AS_ATTR_RE: Final[re.Pattern] = re.compile(r"""([\w:-]+)\s*=\s*(?:"([^"]*)"|'([^']*)')""")
SAY_AS_PLACEHOLDER: Final[str] = "\uE001{}\uE002"
SAY_AS_PLACEHOLDER_RE: Final[re.Pattern] = re.compile("\uE001([0-9]+)\uE002")

TEMPLATE_RE: Final[re.Pattern] = re.compile(r"\\(?:([0-9]{1,2})|g<(\w+)>|(.))", re.DOTALL)


class InputError(ValueError):
    """Invalid input to process_utt/process_text (the server returns 400 for this)."""


def roman2int(s):
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    result = 0
    prev = 0
    for ch in reversed(s):
        val = values[ch]
        result += val if val >= prev else -val
        prev = val
    return result


# ---------------------------------------------------------------------------
# Rule loading and compilation
# ---------------------------------------------------------------------------

def load_nested_files(rules, resource_paths):
    res = []
    for r in rules:
        if r["rule_type"] == "file":
            path = io.find_file(r["file"], resource_paths)
            if path is None:
                raise IOError(f"Failed to find nested textproc rules {r['file']}")
            with open(path, "r") as fh:
                res.extend(json.load(fh))
        else:
            res.append(r)
    return res


def load_rbnf_engine(rbnf_lang, rbnf_file, resource_paths):
    """Create an RbnfEngine, either from the rules bundled with unicode-rbnf,
    or from a custom CLDR-style XML file (for languages not covered by unicode-rbnf).
    """
    if not rbnf_lang:
        return None
    if rbnf_file:
        path = io.find_file(rbnf_file, resource_paths)
        if path is None:
            raise IOError(f"Failed to find rbnf file {rbnf_file}")
        engine = RbnfEngine(language=rbnf_lang)
        with open(path, "r", encoding="utf-8") as fh:
            engine.load_xml(et.fromstring(fh.read()))
        log.info(f"Loaded rbnf rules for {rbnf_lang} from {path}")
        return engine
    return RbnfEngine.for_language(rbnf_lang)


def expand_placeholders(s: str):
    for k, v in PLACEHOLDERS.items():
        s = s.replace(k, v)
    return s


LITERAL_PART_RE: Final[re.Pattern] = re.compile(r"^[^\s()\[\]{}\\|*+?^$]+$")


def _literal(part: str):
    """True if an acronym/abbrev input part is a plain string (not a regexp)."""
    return LITERAL_PART_RE.match(part) is not None


def _left_boundary(part: str):
    return r"(?<!\w)" if re.match(r"\w", part) else ""


def _right_boundary(part: str):
    # An abbreviation may end with a dot, which is then part of the abbreviation.
    # A dot at the end of the utterance is kept as a full stop (not part of the
    # abbreviation). Otherwise the abbreviation must end at a word boundary.
    return r"(?:\.(?!\s*$)|(?!\w))" if re.search(r"\w$", part) else ""


def compile_rule_input(rule):
    """Return the regexp (as a string) for a rule's input.

    utterance/token: the input is a regexp (placeholders are expanded).

    acronym: space separated parts, e.g. "f kr". Each part may be followed by a
        dot and/or whitespace. Matches "f.Kr", "f Kr", "F.Kr.", "f. kr." and
        "fkr". With "require_separator": true, a dot or whitespace is required
        between the parts, so "fkr" doesn't match.

    abbrev: space separated parts, e.g. "({numeric}) kHz" or "dvs". Between the
        parts, whitespace is optional. The last part may be followed by a dot
        (a dot at the end of the utterance is kept as a full stop).
        Matches "10kHz", "10 kHz", "10 kHz.".

    In acronym/abbrev input, parts that look like plain strings are escaped;
    other parts (e.g. "({numeric})") are used as regexps.
    """
    rt = rule["rule_type"]
    inp = rule["input"]
    if rt in ["utterance", "token"]:
        return expand_placeholders(inp)

    parts = inp.split()
    if len(parts) == 0:
        raise IOError(f"Empty input for rule {rule}")
    regex_parts = []
    for i, p in enumerate(parts):
        if _literal(p):
            # literal parts can't have dots inside, they are handled by the separators
            rp = re.escape(p.rstrip("."))
            if rt == "acronym" and i < len(parts) - 1:
                if rule.get("require_separator", False):
                    rp = rp + r"(?:\.\s*|\s+)"
                else:
                    rp = rp + r"\.?\s*"
            elif rt == "abbrev" and i < len(parts) - 1:
                rp = rp + r"\s*"
            regex_parts.append(rp)
        else:
            rp = expand_placeholders(p)
            if i < len(parts) - 1:
                rp = rp + r"\s*" if rt == "abbrev" else rp + r"\s+"
            regex_parts.append(rp)
    first, last = parts[0], parts[-1]
    left = _left_boundary(first) if _literal(first) else r"(?<![\w.,])"
    right = _right_boundary(last) if _literal(last) else r"(?![\w])"
    return left + "".join(regex_parts) + right


def load_config(json_config):
    textprocs = {}
    with open(json_config, "r") as file:
        data = json.load(file)
        resource_paths = [os.path.expandvars(x) for x in data["resource_paths"]]
        if "logger" in data:
            log.configure("textproc", data["logger"].get("handler", log.default_handler), data["logger"].get("level", log.default_level))
        else:
            log.configure("textproc", log.default_handler, log.default_level)

        for component in data["textprocs"]:
            name = component["name"]
            if not component["enabled"]:
                continue
            tp = load_textproc(name, component["lang"], component["rules"], resource_paths)
            textprocs[name] = tp
            log.info(f"Loaded textproc {name} with {len(tp.rewrite_rules)} rules")
    return textprocs


def load_textproc(name, lang, rules_file, resource_paths):
    path = io.find_file(rules_file, resource_paths)
    if path is None:
        raise IOError(f"Failed to find textproc rules {rules_file}")
    with open(path, "r") as fh:
        rules = json.load(fh)
    sentence_split_re = None
    if rules.get("sentence_split_re"):
        sentence_split_re = re.compile(rules["sentence_split_re"])
    token_split_re = re.compile(rules["token_split_re"])
    p_re = f"^((?:{rules['punctuation_re']})*)(.*?)((?:{rules['punctuation_re']})*)$"
    punctuation_re = re.compile(p_re)
    rewrite_rules = load_nested_files(rules["rules"], resource_paths)
    rbnf_lang = rules.get("rbnf_lang", None)
    rbnf_engine = load_rbnf_engine(rbnf_lang, rules.get("rbnf_file", None), resource_paths)
    for id, r in enumerate(rewrite_rules, start=1):
        rt = r.get("rule_type", "")
        if rt == "file":
            raise IOError(f"A nested rule file cannot contain nested rule files: {r}")
        if rt not in RULE_TYPES:
            raise IOError(f"Invalid rule type: '{rt}' for rule {r}. Valid types: {RULE_TYPES}")
        for k in ["input", "output", "tests"]:
            if k not in r:
                raise IOError(f"{k} must be specified for rule {r}")
        r["id"] = id
        r["input_regex"] = compile_rule_input(r)
        flags = re.IGNORECASE if r.get("ignore_case", True) else 0
        try:
            r["input_compiled"] = re.compile(r["input_regex"], flags)
        except re.error as e:
            raise IOError(f"Invalid input regexp /{r['input_regex']}/ for rule {r}: {e}")
        check_output_groups(r)
    comp_delim = rules.get("rbnf_compound_delimiter", None)
    comp_delim_repeated = None if comp_delim is None else re.compile(f"({re.escape(comp_delim)})+")
    return Textproc(
        name=name,
        lang=lang,
        rbnf_lang=rbnf_lang,
        rbnf_file=rules.get("rbnf_file", None),
        sentence_split_re=sentence_split_re,
        token_split_re=token_split_re,
        punctuation_re=punctuation_re,
        rbnf_engine=rbnf_engine,
        rbnf_compound_delimiter=comp_delim,
        rbnf_compound_delimiter_repeated=comp_delim_repeated,
        rewrite_rules=rewrite_rules,
        tests=rules.get("tests", []),
        enabled=rules.get("enabled", True),
        fail_on_error=rules.get("fail_on_error", True),
    )


# ---------------------------------------------------------------------------
# Segments
# ---------------------------------------------------------------------------

@dataclass
class Segment:
    """A part of the utterance.

    orig:    the original input text
    cur:     the current text, after the rules applied so far
    changed: True if a rule has rewritten this segment
    glue:    True if there was no whitespace between this segment and the previous one
    item:    for locked segments (say-as, phonemes, input aliases), the input item.
             No rules are applied to locked segments.
    """
    orig: str
    cur: str
    changed: bool = False
    glue: bool = False
    item: dict = None

    @property
    def locked(self):
        return self.item is not None


def expand_template(template: str, m: re.Match, real: str):
    """Like Match.expand, but group values are taken from `real` (the unmasked string)."""
    def grp(g):
        a, b = m.span(g)
        return "" if a < 0 else real[a:b]

    def repl(x):
        if x.group(1) is not None:
            return grp(int(x.group(1)))
        if x.group(2) is not None:
            g = x.group(2)
            return grp(int(g) if g.isdigit() else g)
        c = x.group(3)
        return {"n": "\n", "t": "\t", "\\": "\\"}.get(c, "\\" + c)
    return TEMPLATE_RE.sub(repl, template)


def check_output_groups(rule):
    """Raise IOError if the rule output refers to a group that the input doesn't have,
    e.g. \\1 with no (...) in the input. Otherwise this would only fail when a
    sentence triggers the rule."""
    rex = rule["input_compiled"]
    for x in TEMPLATE_RE.finditer(rule["output"]):
        g = x.group(1) if x.group(1) is not None else x.group(2)
        if g is None:
            continue
        if g.isdigit():
            if int(g) > rex.groups:
                raise IOError(f"Output refers to group \\{g}, but the input /{rule['input_regex']}/ has {rex.groups} group(s), in rule {rule.get('id')}: {rule['input']} -> {rule['output']}")
        elif g not in rex.groupindex:
            raise IOError(f"Output refers to group <{g}>, which is not in the input /{rule['input_regex']}/, in rule {rule.get('id')}: {rule['input']} -> {rule['output']}")


def normalise_space(s: str):
    return " ".join(s.split())


def mask_tagged(s: str):
    """Replace whitespace delimited words containing tags with mask characters (same length)."""
    if TAG_DELIM not in s:
        return s
    return re.sub(r"\S*\|\|\|\S*", lambda m: MASK_CHAR * len(m.group(0)), s)


# ---------------------------------------------------------------------------
# Textproc
# ---------------------------------------------------------------------------

@dataclass
class Textproc:
    name: str
    lang: str
    rbnf_lang: str
    sentence_split_re: object
    token_split_re: object
    punctuation_re: object
    rbnf_engine: object
    rbnf_compound_delimiter: object
    rbnf_compound_delimiter_repeated: object
    rewrite_rules: list
    tests: list
    fail_on_error: bool
    enabled: bool
    rbnf_file: object = None  # custom rbnf XML file (rbnf_file in the rules), or None

    # cache for split_punct (not a dataclass field, so not part of /list output)
    _split_punct_cached = None

    def __str__(self):
        return f"{asdict(self)}"

    def as_json(self):
        """For /list: the dataclass fields, except that the rbnf engine is summarised as
        language + rbnf_file (None for the rules bundled with unicode-rbnf), without its
        rulesets (they are large: ~40 KB for Swedish, ~200 KB for Basque)."""
        res = {f.name: getattr(self, f.name) for f in fields(self)}
        if self.rbnf_engine is not None:
            res["rbnf_engine"] = {
                "language": self.rbnf_lang,
                "rbnf_file": self.rbnf_file,
            }
        return res

    # ---- numbers -----------------------------------------------------------

    def rbnfify(self, number, fmt=None):
        opts = FormatOptions.PRESERVE_SOFT_HYPENS
        res = f"{number}"
        if fmt is None and self.rbnf_engine:
            res = self.rbnf_engine.format_number(number=number, options=opts).text
        elif fmt == SPELLOUT_NUMBER:
            resx = []
            for n in f"{number}":
                if INT_RE.match(n) and self.rbnf_engine:
                    resx.append(self.rbnf_engine.format_number(number=n, options=opts).text)
                else:
                    resx.append(n)
            res = " ".join(resx)
        elif isinstance(fmt, str) and self.rbnf_engine is not None:
            # explicit rbnf ruleset name, from the tag ruleset=NAME
            res = self.rbnf_engine.format_number(number=number, ruleset_names=[fmt], options=opts).text
        elif self.rbnf_engine is not None:
            res = self.rbnf_engine.format_number(number=number, purpose=fmt, options=opts).text
        if self.rbnf_compound_delimiter is not None:
            res = res.replace(SOFT_HYPHEN, self.rbnf_compound_delimiter)
            res = res.replace(" ", self.rbnf_compound_delimiter)
            res = self.rbnf_compound_delimiter_repeated.sub(self.rbnf_compound_delimiter, res)
        return res

    def is_roman(self, s: str):
        return ROMAN_RE.match(s) and not ROMAN_RE_EXCEPTION.match(s)

    def process_numeral(self, s: str):
        fs = s.split(TAG_DELIM, maxsplit=1)
        s = fs[0]
        tags = []
        if len(fs) > 1:
            tags = fs[1].split(TAG_DELIM)
        formatPurpose = None
        if "ordinal" in tags:
            formatPurpose = FormatPurpose.ORDINAL
        if "year" in tags:
            formatPurpose = FormatPurpose.YEAR
        if SPELLOUT_NUMBER in tags:
            formatPurpose = SPELLOUT_NUMBER
        for tag in tags:
            # use a specific rbnf ruleset, e.g. ruleset=spellout-stem
            if tag.startswith(RULESET_TAG_PREFIX):
                formatPurpose = tag[len(RULESET_TAG_PREFIX):]
        processed_token = s
        if len(s) > 1 and self.is_roman(s):
            processed_token = self.rbnfify(roman2int(s), formatPurpose)
        elif self.is_roman(s) and ("roman" in tags or "ordinal" in tags):
            processed_token = self.rbnfify(roman2int(s), formatPurpose)
        elif YEAR_RE.match(s):
            if formatPurpose is None:
                formatPurpose = FormatPurpose.YEAR
            processed_token = self.rbnfify(int(s), formatPurpose)
        elif INT_RE.match(s):
            processed_token = self.rbnfify(int(s), formatPurpose)
        elif FLOAT_RE.match(s):
            processed_token = self.rbnfify(float(s), formatPurpose)
        elif COMMA_FLOAT_RE.match(s):
            processed_token = self.rbnfify(float(s.replace(",", ".")), formatPurpose)
        elif SPELLOUT_NUMBER in tags:
            processed_token = self.rbnfify(s, formatPurpose)
        return processed_token, tags

    # ---- tokenisation ------------------------------------------------------

    def split_ws(self, s: str):
        return [t for t in self.token_split_re.split(s) if t != ""]

    def toksplit(self, utt: str, process_numeral=True):
        res = []
        for t in self.split_ws(utt):
            m = self.punctuation_re.match(t)
            if m is None:
                raise Exception(f"Expected token '{t}' to match punctuation_re /{self.punctuation_re.pattern}/")
            prepunct, word, postpunct = m.group(1), m.group(2), m.group(3)
            if process_numeral:
                word2, tags = self.process_numeral(word)
            else:
                word2, tags = word, []
            if "spellout" in tags and len(word2) > 1:
                res.extend(self.spellout_subtokens(word2, tags, prepunct, postpunct))
                continue
            w = {"input": t, "word": word2}
            if tags:
                w["tags"] = tags
            if prepunct:
                w["prepunct"] = prepunct
            if postpunct:
                w["postpunct"] = postpunct
            res.append(w)
        return res

    @staticmethod
    def spellout_subtokens(word: str, tags: list, prepunct: str, postpunct: str):
        """A word tagged spellout (e.g. CC|||spellout) is split into one sub-token per
        character, so that each character can be looked up on its own in the lexicon.
        Prepunct goes on the first sub-token, postpunct on the last. A nodelim tag
        only applies to the last sub-token (the characters are always separated)."""
        res = []
        chars = list(word)
        for i, c in enumerate(chars):
            first, last = i == 0, i == len(chars) - 1
            sub_tags = [tg for tg in tags if tg != "nodelim" or last]
            w = {"input": (prepunct if first else "") + c + (postpunct if last else ""), "word": c, "tags": sub_tags}
            if first and prepunct:
                w["prepunct"] = prepunct
            if last and postpunct:
                w["postpunct"] = postpunct
            res.append(w)
        return res

    # ---- say-as ------------------------------------------------------------

    @staticmethod
    def say_as_item(attrs: str, content: str):
        item = {"type": "say-as", "text": content}
        for m in SAY_AS_ATTR_RE.finditer(attrs):
            item[m.group(1)] = m.group(2) if m.group(2) is not None else m.group(3)
        return item

    def split_say_as(self, text: str):
        """Split a text string with inline <say-as> elements into text and say-as items."""
        items = []
        i = 0
        for m in SAY_AS_RE.finditer(text):
            if m.start() > i:
                items.append({"type": "text", "text": text[i:m.start()]})
            if m.group(2) is None:
                # self-closing <say-as .../>: no content to speak, so the markup is removed
                log.warning(f"Ignoring self-closing say-as element without content: {m.group(0)}")
            else:
                items.append(self.say_as_item(m.group(1), m.group(2)))
            i = m.end()
        if i < len(text):
            items.append({"type": "text", "text": text[i:]})
        return items

    # ---- segments ----------------------------------------------------------

    def items2segments(self, items: list):
        segs = []
        for item in items:
            t = item.get("type")
            if t == "text":
                for sub in self.split_say_as(item["text"]):
                    if sub["type"] == "text":
                        for i, tok in enumerate(self.split_ws(sub["text"])):
                            segs.append(Segment(orig=tok, cur=tok))
                    else:
                        segs.append(Segment(orig=sub["text"], cur=sub["text"], item=sub))
            elif t in ["alias", "phonemes", "say-as"]:
                segs.append(Segment(orig=item.get("text", ""), cur=item.get("alias", item.get("text", "")), item=item))
            else:
                raise InputError(f"Unknown item type: {item}")
        return segs

    @staticmethod
    def open_runs(segs: list):
        """Yield (start, end) index ranges of consecutive unlocked segments."""
        start = None
        for i, s in enumerate(segs):
            if s.locked:
                if start is not None:
                    yield start, i
                    start = None
            elif start is None:
                start = i
        if start is not None:
            yield start, len(segs)

    @staticmethod
    def join_text(segs: list, attr: str):
        """Like join_segments, but only the string (no offsets): faster, used for matching."""
        return "".join(getattr(s, attr) if (i == 0 or s.glue) else " " + getattr(s, attr)
                       for i, s in enumerate(segs))

    def prepare_runs(self, segs: list):
        """The text of each run of unlocked segments, unmasked and masked, for matching.
        Computed once and reused by all rules until a rule changes the segments."""
        runs = []
        for a, b in self.open_runs(segs):
            real = self.join_text(segs[a:b], "cur")
            if b != len(segs):
                # followed by a locked segment: not the end of the utterance
                real = real + NOT_END_SENTINEL
            runs.append((a, b, real, mask_tagged(real)))
        return runs

    @staticmethod
    def join_segments(segs: list, attr: str):
        """Join segment texts, using a space unless the segment is glued to the previous one."""
        out = []
        offsets = []
        pos = 0
        for i, s in enumerate(segs):
            if i > 0 and not s.glue:
                out.append(" ")
                pos += 1
            txt = getattr(s, attr)
            offsets.append((pos, pos + len(txt)))
            out.append(txt)
            pos += len(txt)
        return "".join(out), offsets

    def apply_utterance_rule(self, rule, run: list, real: str, masked: str):
        """real/masked: the run's text from prepare_runs (with NOT_END_SENTINEL if the run
        is followed by a locked segment). Returns the new run, or None if nothing changed."""
        rex = rule["input_compiled"]
        if rex.search(masked) is None:
            # most rules don't match most utterances
            return None
        matches = []
        for m in rex.finditer(masked):
            if m.start() == m.end():
                continue
            if MASK_CHAR in m.group(0):
                continue
            repl = expand_template(rule["output"], m, real)
            if normalise_space(repl) == normalise_space(real[m.start():m.end()]):
                continue
            matches.append((m.start(), m.end(), repl))
        if not matches:
            return None

        # 1. split unchanged segments at match boundaries (glue keeps the joined text identical)
        cuts = sorted({c for a, b, _ in matches for c in (a, b)})
        _, offsets = self.join_segments(run, "cur")
        split_run = []
        for s, (st, en) in zip(run, offsets):
            inner = cuts[bisect.bisect_right(cuts, st):bisect.bisect_left(cuts, en)]
            if s.changed or not inner:
                split_run.append(s)
                continue
            points = [st] + inner + [en]
            for j in range(len(points) - 1):
                piece = s.cur[points[j] - st:points[j + 1] - st]
                split_run.append(Segment(orig=piece, cur=piece, glue=(s.glue if j == 0 else True)))
        run = split_run
        _, offsets = self.join_segments(run, "cur")
        starts = [st for st, en in offsets]
        ends = [en for st, en in offsets]

        # 2. cluster segments touched by the same match (or by matches sharing a segment)
        clusters = []  # [first_seg, last_seg, start_char, end_char, [matches]]
        for a, b, repl in matches:
            # segments touched by the match: st < b and en > a (offsets are sorted)
            i0 = bisect.bisect_right(ends, a)
            i1 = bisect.bisect_left(starts, b) - 1
            if i0 > i1:
                continue
            if clusters and clusters[-1][1] >= i0:
                c = clusters[-1]
                c[1] = max(c[1], i1)
                c[3] = max(c[3], b, offsets[i1][1])
                c[4].append((a, b, repl))
            else:
                clusters.append([i0, i1, min(a, offsets[i0][0]), max(b, offsets[i1][1]), [(a, b, repl)]])

        # 3. build new segment list
        res = []
        prev = 0
        for i0, i1, ca, cb, ms in clusters:
            res.extend(run[prev:i0])
            text = real[ca:cb]
            for a, b, repl in sorted(ms, reverse=True):
                text = text[:a - ca] + repl + text[b - ca:]
            orig, _ = self.join_segments(run[i0:i1 + 1], "orig")
            # a replacement starting/ending with whitespace separates it from glued neighbours
            glue = run[i0].glue and not text[:1].isspace()
            res.append(Segment(orig=orig, cur=normalise_space(text), changed=True, glue=glue))
            prev = i1 + 1
            if text[-1:].isspace() and prev < len(run) and run[prev].glue:
                n = run[prev]
                run[prev] = Segment(orig=n.orig, cur=n.cur, changed=n.changed, glue=False, item=n.item)
        res.extend(run[prev:])
        return res

    def apply_token_rule_to_token(self, rule, tok: str):
        """Returns the rewritten token, or None if the rule doesn't apply."""
        if TAG_DELIM in tok:
            return None
        rex = rule["input_compiled"]

        def rewrite(s):
            # only the match at the start of the word is replaced; the rest of the word is kept
            m = rex.match(s)
            if m is None or m.end() == 0:
                return None
            return expand_template(rule["output"], m, s) + s[m.end():]

        out = rewrite(tok)
        if out is not None:
            return out
        pre, word, post = self.split_punct(tok)
        if word != "" and word != tok:
            out = rewrite(word)
            if out is not None:
                return pre + out + post
        return None

    def apply_token_rule(self, rule, run: list):
        """Returns the new run, or None if nothing changed."""
        res = []
        any_changed = False
        for s in run:
            # an unchanged segment is a single token (split on whitespace when created)
            toks = self.split_ws(s.cur) if s.changed else [s.cur]
            changed = False
            for i, t in enumerate(toks):
                out = self.apply_token_rule_to_token(rule, t)
                if out is not None and out != t:
                    toks[i] = out
                    changed = True
            if changed:
                s = Segment(orig=s.orig, cur=normalise_space(" ".join(toks)), changed=True, glue=s.glue)
                any_changed = True
            res.append(s)
        return res if any_changed else None

    def apply_rule(self, rule, segs: list, runs=None):
        """Apply one rule. runs: from prepare_runs(segs), computed if not given.
        Returns the same list object if nothing changed."""
        if runs is None:
            runs = self.prepare_runs(segs)
        res = []
        prev = 0
        changed = False
        for a, b, real, masked in runs:
            run = segs[a:b]
            if rule["rule_type"] == "token":
                new = self.apply_token_rule(rule, run)
            else:  # utterance, acronym, abbrev
                new = self.apply_utterance_rule(rule, run, real, masked)
            if new is not None:
                res.extend(segs[prev:a])
                res.extend(new)
                prev = b
                changed = True
        if not changed:
            return segs
        res.extend(segs[prev:])
        return res

    def apply_rules(self, segs: list, rules=None):
        runs = None
        for r in (self.rewrite_rules if rules is None else rules):
            try:
                if runs is None:
                    runs = self.prepare_runs(segs)
                new = self.apply_rule(r, segs, runs)
            except Exception as e:
                log.error(f"Failed to apply rule {r.get('id')} {r.get('input')}: {e}")
                raise e
            if new is not segs:
                # the text changed: recompute the run texts before the next rule
                segs = new
                runs = None
        return segs

    def split_punct(self, tok: str):
        """(prepunct, word, postpunct) of a token. Cached, since token rules ask for
        the same tokens many times."""
        if self._split_punct_cached is None:
            def split(t):
                m = self.punctuation_re.match(t)
                return (m.group(1), m.group(2), m.group(3)) if m else ("", t, "")
            self._split_punct_cached = functools.lru_cache(maxsize=20000)(split)
        return self._split_punct_cached(tok)

    def is_punct(self, s: str):
        m = self.punctuation_re.match(s)
        return m is not None and m.group(2) == ""

    def segments2items(self, segs: list):
        """One item per segment, except that unchanged punctuation glued to a
        neighbour (e.g. the comma in "Karl XII,") is merged into the neighbour's item."""
        groups = []
        for s in segs:
            merge = (groups and s.glue and not s.locked and not groups[-1][-1].locked
                     and ((not s.changed and self.is_punct(s.cur))
                          or (not groups[-1][-1].changed and self.is_punct(groups[-1][-1].cur))))
            if merge:
                groups[-1].append(s)
            else:
                groups.append([s])
        items = []
        for g in groups:
            if g[0].locked:
                items.append(dict(g[0].item))
                continue
            orig = "".join(s.orig for s in g)
            if any(s.changed for s in g):
                items.append({"type": "alias", "text": orig, "alias": "".join(s.cur for s in g)})
            else:
                items.append({"type": "text", "text": orig})
        return items

    @staticmethod
    def segments2string(segs: list):
        return Textproc.join_segments(segs, "cur")[0]

    # ---- public API --------------------------------------------------------

    def process_text(self, text: str):
        # protect say-as elements from sentence splitting
        say_as = []

        def protect(m):
            say_as.append(m.group(0))
            return SAY_AS_PLACEHOLDER.format(len(say_as) - 1)
        acc = SAY_AS_RE.sub(protect, text)
        if self.sentence_split_re is not None:
            m = self.sentence_split_re.search(acc)
            while m:
                acc = self.sentence_split_re.sub("\\1\t\\2", acc)  # gen2: keep the sentence final punctuation
                m = self.sentence_split_re.match(acc)
        utts = []
        for utt in acc.split("\t"):
            utt = SAY_AS_PLACEHOLDER_RE.sub(lambda m: say_as[int(m.group(1))], utt)
            utts.append(self.process_utt(utt))
        return utts

    @staticmethod
    def validate_input(input: object, input_type: str):
        """Return the input as a list of items. Raises InputError for invalid input
        (the server turns this into a 400 response)."""
        if input_type == "text":
            if not isinstance(input, str):
                raise InputError(f"input_type 'text' requires a string input, got {type(input).__name__}")
            return [{"type": "text", "text": input}]
        if not isinstance(input, list):
            raise InputError(f"input_type '{input_type}' requires a list of items (dicts with 'type' and 'text'), got {type(input).__name__}. For plain text, use input_type 'text'")
        required = {"text": ["text"], "alias": ["text", "alias"], "phonemes": ["text", "phonemes"], "say-as": ["text"]}
        for i, item in enumerate(input):
            if not isinstance(item, dict):
                raise InputError(f"Input item {i} must be a dict, got {type(item).__name__}: {item}")
            t = item.get("type")
            if t not in required:
                raise InputError(f"Input item {i} has invalid type '{t}' (valid types: {list(required)}): {item}")
            for k in required[t]:
                if not isinstance(item.get(k), str):
                    raise InputError(f"Input item {i} of type '{t}' requires a string '{k}': {item}")
        return input

    def process_utt(self, input: object, input_type="text"):
        log.info(f"textproc_gen2.process_utt called with {input} / {input_type}")
        items = self.validate_input(input, input_type)
        segs = self.items2segments(items)
        segs = self.apply_rules(segs)
        res = self.segments2items(segs)
        # the input text, with the original spacing (also where rules have split a word)
        derived_input_text = self.join_segments(segs, "orig")[0]

        for i, item in enumerate(res):
            t = item["type"]
            if t == "phonemes":
                # same output format as textproc_gen1.py
                res[i] = {"text": item["text"], "type": t,
                          "words": [{"word": item["text"], "phonemes": item["phonemes"]}]}
            elif t == "text":
                item["words"] = self.toksplit(item["text"])
            elif t == "alias":
                if "words" not in item:
                    item["words"] = self.toksplit(item["alias"])
            elif t == "say-as":
                # kept as-is: no rules, no number expansion
                item["words"] = self.toksplit(item["text"], process_numeral=False)

        derived_output = ""
        for item in res:
            for token in item["words"]:
                # for punctuation on its own, we use the word attribute
                if token.get("word", "") == "":
                    token["word"] = token.get("prepunct", "") + token.get("postpunct", "")
                    token.pop("prepunct", None)
                    token.pop("postpunct", None)
                derived_output += f"{token.get('prepunct', '')}{token['word']}{token.get('postpunct', '')}"
                if "nodelim" not in token.get("tags", []):
                    derived_output += " "
        derived_output = derived_output.replace("  ", " ")
        return {
            "input": input,
            "derived_input_text": derived_input_text,
            "derived_output_text": derived_output.strip(),
            "tokens": res,
        }

    def apply_single_rule(self, rule, text: str):
        """Apply one rule to a text, returning the rewritten text (used by rule tests)."""
        segs = self.items2segments([{"type": "text", "text": text}])
        segs = self.apply_rule(rule, segs)
        return self.segments2string(segs)

    # ---- tests -------------------------------------------------------------

    def test_equal(self, expect: str, result: str):
        """Compare test output, ignoring whitespace before trailing punctuation
        (e.g. "1994|||year ." == "1994|||year.")."""
        def norm(s):
            s = normalise_space(s)
            return re.sub(r" +(?=[.,;:?!]+$)", "", s)
        return norm(expect) == norm(result)

    def self_tests(self):
        errs = []
        nOK = 0
        for test in self.tests:
            result_text = self.process_utt(test["from"])["derived_output_text"]
            if self.test_equal(test["to"], result_text):
                nOK += 1
            else:
                err = f"textproc selftest {self.name} COMBINED | {test['from']} -> expected: <{test['to']}> got: <{result_text}> | FAILED"
                log.error(err)
                errs.append(err)
        for r in self.rewrite_rules:
            for test in r["tests"]:
                result_text = self.apply_single_rule(r, test["from"])
                if self.test_equal(test["to"], result_text):
                    nOK += 1
                else:
                    err = f"textproc selftest {self.name} rule #{r['id']} ({r['rule_type']}: {r['input']}) | {test['from']} -> expected: <{test['to']}> got: <{result_text}> | FAILED"
                    log.error(err)
                    errs.append(err)
        log.info(f"textproc selftests {self.name}: {nOK} OK, {len(errs)} failed")
        return errs
