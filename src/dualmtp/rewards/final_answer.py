"""Score the final stated answer, without searching the reasoning for a match."""

import re
from functools import lru_cache

from math_verify import LatexExtractionConfig, parse, verify

SCORING_PROTOCOL = "final-answer"
_MARKER = re.compile(
    r"(?P<box>\\(?:boxed|fbox)\b)|(?P<hash>####)|"
    r"(?P<label>\b(?:the\s+)?(?:final\s+)?answer\s*"
    r"(?:(?:in the (?:box|required format))\s*)?(?:is\b|equals\b|[:=]))",
    re.IGNORECASE,
)
_NUMBER = re.compile(
    r"[+-]?(?:\d+(?:,\d{3})*(?:\.\d*)?|\.\d+)"
    r"(?:[eE][+-]?\d+)?(?:\s*/\s*[+-]?\d+)?"
)
_MATH_SPAN = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|(?<!\$)\$([^$\n]+)\$(?!\$)", re.S)
_ROLE = re.compile(r"(?:^|(?<=[.\n]))(?:assistant|user|system|human)\s*:?[ \t]*(?:\n|$)|^[ \t]*(?:assistant|user|system|human):[ \t]*", re.I | re.M)
_CONCLUSION = re.compile(r"\b(?:therefore|thus|hence|so|finally|altogether|in total|we (?:get|obtain|conclude))\b", re.I)
_ALTERNATIVE = re.compile(r"\b(?:or|instead|alternatively)\b", re.I)
_UNIT_WORDS = re.compile(r"[a-zA-Z]+(?:['’][a-zA-Z]+)?(?:[ -][a-zA-Z]+(?:['’][a-zA-Z]+)?)*[.!]?$")
_NON_UNITS = re.compile(r"\b(?:and|or|not|but|is|are|was|were|plus|minus|times|divided|instead|then)\b", re.I)
_UNITS = re.compile(r"\b(?:dollars?|cents?|pounds?|ounces?|kilograms?|grams?|tons?|hours?|minutes?|seconds?|days?|weeks?|months?|years?|meters?|metres?|kilometers?|centimeters?|miles?|feet|foot|inches?|yards?|liters?|litres?|gallons?|degrees?|percent|apples?|marbles?|people|persons?|students?|books?|bags?|items?|pieces?|tickets?|coins?|eggs?|glasses?|windows?|animals?|trees?|packs?)\b", re.I)
_QUANTITY_UNITS = re.compile(r"\b(?:children|mugs?|outfits?|integers?|points?|rodents?|helmets?|footballs?|carrot sticks?|records?|representatives?)\b", re.I)
_DECLARATION = re.compile(r"\b(?:is|are|as|be|has|have|equals?|gives?|total|factor|invested|spent|paid)\b", re.I)


def _clean(value):
    value = value.strip().strip('*').strip()
    value = re.sub(r'\\end\{(?:align\*?|aligned|equation\*?)\}\s*$', '', value).strip()
    value = re.sub(r'\\\\\[[\d.]+(?:cm|mm|pt|em)\]\s*$', '', value).strip()
    value = value.rstrip('.').rstrip()
    for left, right in ((r"\(", r"\)"), (r"\[", r"\]"), ("$$", "$$"), ("$", "$")):
        if value.startswith(left) and value.endswith(right):
            value = value[len(left):-len(right)].strip()
            break
    return value.rstrip('.').rstrip()


def _first_response(text):
    """Remove generated chat turns, not words inside the mathematical solution."""
    text = re.sub(r'^\s*assistant(?:\s*:\s*|\s*\n)', '', text, flags=re.I)
    boundaries = [m.start() for m in _ROLE.finditer(text)]
    boundaries += [m.start() for m in re.finditer(r'^Human[ \t]+|(?<=\d)assistant(?=\s|$)', text, re.M)]
    boundaries += [m.start() for m in re.finditer(r'<\|(?:eot_id|im_end|start_header_id)\|>', text)]
    return text[:min(boundaries)] if boundaries else text


def _box_end(tail):
    if not tail.startswith('{'):
        return None
    depth = 0
    slashes = 0
    for index, char in enumerate(tail):
        if char == '\\':
            slashes += 1
            continue
        if slashes % 2:
            slashes = 0
            continue
        slashes = 0
        depth += (char == '{') - (char == '}')
        if depth == 0:
            return index + 1
    return None


def _balanced_box(tail):
    end = _box_end(tail)
    return _clean(tail[1:end - 1]) or None if end else None


def _answer_value(fragment):
    """Separate a stated value from its delimiters, unit, or following prose."""
    value = _clean(fragment)
    ordinal = re.fullmatch(r'(\d+)\^\{\\text\{(?:st|nd|rd|th)\}\}(?:\s*\\text\{\s*grade\})?', value)
    if ordinal:
        return ordinal.group(1)
    if not value or _ALTERNATIVE.search(value):
        return None
    span = _MATH_SPAN.match(value)
    if span:
        rest = value[span.end():].strip()
        if re.search(r'\d|[=+*/]|\b(?:and|but|not)\b', rest, re.I):
            return None
        return _clean(next(g for g in span.groups() if g is not None)) or None
    # A leading dollar sign without a closing delimiter denotes currency.
    value = value.lstrip('$').strip()
    unit_tex = re.fullmatch(r'(.+?)\s*\\+(?:text|mathrm)\{\s*([^{}]+)\s*\}', value)
    if unit_tex and _UNITS.search(unit_tex.group(2)) and not _NON_UNITS.search(unit_tex.group(2)):
        value = unit_tex.group(1).strip()
    number = _NUMBER.match(value)
    if number:
        suffix = value[number.end():]
        rest = suffix.strip()
        if suffix[:1].isspace() and _UNIT_WORDS.fullmatch(rest) and (_UNITS.search(rest) or _QUANTITY_UNITS.search(rest)) and not _NON_UNITS.search(rest):
            return _clean(number.group())
    return value or None


def _terminal_conclusion(text, *, marked=False):
    """Read the terminal conclusion, never scan earlier reasoning for a number."""
    # Diagram source can follow an already complete answer.
    text = re.sub(r'\[asy\].*?(?:\[/asy\]|$)', '', text, flags=re.S).strip()
    if not text:
        return None
    line = text.splitlines()[-1].strip()
    if line in (r'\]', '$$', r'\end{align*}', r'\end{align}'):
        line = text.rsplit('\n\n', 1)[-1]
    sentence = re.split(r'(?<=[.!?])\s+(?=[A-Z])', line)[-1].strip()
    if re.search(r'\b(?:therefore|thus|hence|so|finally|we (?:get|obtain|conclude))\s*[,.:;]*\s*$', sentence, re.I):
        return None
    cues = [m for m in _CONCLUSION.finditer(sentence) if sentence[m.end():].strip(' ,.!')]
    cue = bool(cues)
    if cue:
        sentence = sentence[cues[-1].start():]
        restatement = re.search(r'\d[\d .()]*[+*/-][\d .()+*/-]+,\s*or\s+(.+)$', sentence, re.I)
        if restatement:
            value = _answer_value(restatement.group(1))
            if value and _NUMBER.fullmatch(value):
                return value
    if _ALTERNATIVE.search(sentence):
        percentage = re.search(r'([\d.]+)\s+or\s+(\d+(?:\.\d+)?%)', sentence, re.I)
        if percentage and _constant_equivalent(*percentage.groups()) is True:
            return percentage.group(2)
        return None
    textual = re.search(r'\bis\s+(even|odd|positive|negative|prime|composite|true|false)[.!]?$', sentence, re.I)
    if textual:
        return r'\text{' + textual.group(1).lower() + '}'
    direction = re.search(r'\b(?:facing|faces?|direction is)\s+(north|south|east|west|northeast|northwest|southeast|southwest)\b', sentence, re.I)
    if direction:
        return r'\text{' + direction.group(1).lower() + '}'
    person = re.search(r'\b([A-Z][a-z]+)\s+(?:would\s+)?(?:earn|make|receive)s?\s+the\s+(?:most|least)\b', sentence)
    if person:
        return r'\text{' + person.group(1) + '}'
    explained = re.search(r'\b(?:is|are|equals)\s+(\$?' + _NUMBER.pattern + r')\s*,\s*(?:which|where)\b(.*)', sentence, re.I)
    if explained and not re.search(r'\d|[=+*/]|\b(?:not|incorrect|wrong|invalid|instead|but)\b', explained.group(2), re.I):
        return _answer_value(explained.group(1))

    calculations = list(re.finditer(r'<<([^<>]+)=([^<>]+)>>', sentence))
    if calculations:
        last = calculations[-1]
        result = _clean(last.group(2).rsplit('=', 1)[-1])
        displayed = _NUMBER.match(sentence[last.end():].lstrip(' $'))
        if displayed and _NUMBER.fullmatch(result):
            suffix = sentence[last.end():].lstrip(' $')[displayed.end():]
            value_suffix = re.split(r'\bfor\b', suffix, maxsplit=1, flags=re.I)[0]
            if not re.search(r'[=+*]|\b(?:but|then|not|instead|final|answer|plus|minus)\b', suffix, re.I) and not re.search(r'\band\s+\$?\d', value_suffix, re.I):
                return _clean(displayed.group())

    spans = list(_MATH_SPAN.finditer(sentence))
    if spans:
        last = spans[-1]
        value = next(g for g in last.groups() if g is not None)
        suffix = sentence[last.end():]
        if (marked or cue or '=' in value or _DECLARATION.search(sentence)) and not re.search(r'\d|[=+*/]|\b(?:and|but|then|not)\b', suffix, re.I):
            return _answer_value(value)

    # A terminal equality or a conclusion clause identifies a value locally.
    if '=' in sentence:
        return _answer_value(sentence.rsplit('=', 1)[-1])
    if marked or cue or _DECLARATION.search(sentence):
        clause = re.split(r'\b(?:is|are|equals|gives|gets?|has|have|needs?|earns?|costs?|weighs?|receives?|invested|spent|paid|of)\b|:', sentence, flags=re.I)[-1].strip()
        clause = re.sub(r'^(?:therefore|thus|hence|so|finally|we (?:get|obtain|conclude))[, ]*', '', clause, flags=re.I)
        candidate = _answer_value(clause)
        if candidate and (_NUMBER.fullmatch(candidate) or _MATH_SPAN.fullmatch(clause)):
            return candidate
        quantities = list(_NUMBER.finditer(sentence))
        if len(quantities) == 1:
            quantity = quantities[0]
            suffix = sentence[quantity.end():].strip(' .')
            if _UNIT_WORDS.fullmatch(suffix) and (_UNITS.match(suffix) or _QUANTITY_UNITS.match(suffix)) and not _NON_UNITS.search(suffix):
                return _clean(quantity.group())
    return None


def _constant_equivalent(left, right):
    """Compare two stated constants, independently of the reference answer."""
    normalized = []
    for value in (left, right):
        value = _clean(value)
        literal = re.sub(r'\\(?:sqrt|frac|dfrac|tfrac|cdot|times|div|pi|left|right|quad|qquad|[,!;:%])', '', value)
        # Function values, variables, and base subscripts require problem context.
        if re.search(r'[^\d\s.,+*/^(){}%\-]', literal):
            return None
        value = re.sub(r'(?<=[\d)])\s*(?=\()', r'\\cdot ', value)
        normalized.append(value)
    a, b = map(_parse_answer, normalized)
    if not a or not b or any(getattr(v, 'free_symbols', set()) for v in a + b):
        return None
    return bool(verify(a, b, strict=True, float_rounding=6, numeric_precision=15, timeout_seconds=2))


def _finish(answer, source, following=''):
    if not answer:
        return None, source
    answer = _clean(answer)
    # Check only the selected answer and its immediate continuation, not the proof.
    denial_pattern = (
        r'(?:(?:but|however|yet|and)\s+)?'
        r'(?:this|it|that|which|the\s+(?:answer|value|solution))\s+'
        r'(?:(?:does\s+not|doesn\x27t)\s+(?:satisfy|solve|work)|'
        r'is\s+(?:incorrect|wrong|invalid|not\s+(?:correct|valid|a\s+solution)))\b'
    )
    if re.match(r'^[\s$.,;]*' + denial_pattern, following, re.I) or re.search(r'\b' + denial_pattern, answer, re.I):
        return None, 'contradictory_answer'
    equality = re.match(r'^\s*\$?\s*=\s*(?![=>])(.+)', following)
    if equality:
        rhs = equality.group(1).strip()
        if not rhs.startswith('$'):
            rhs = re.split(r'\$|\\\]|\n', rhs, maxsplit=1)[0]
        rhs = _answer_value(rhs)
        if rhs and _constant_equivalent(answer, rhs) is False:
            return None, 'contradictory_answer'
    parts = answer.split('=')
    if len(parts) > 1 and any(_constant_equivalent(a, b) is False for a, b in zip(parts, parts[1:])):
        return None, 'contradictory_answer'
    return answer, source


def extract_final_answer(text: str) -> tuple[str | None, str]:
    """Extract independently of the reference; preserve incomplete answer content."""
    text = _first_response(text)
    markers = list(_MARKER.finditer(text))
    if not markers:
        value = _clean(text)
        if _NUMBER.fullmatch(value):
            return _finish(value, 'bare_number')
        value = _terminal_conclusion(text)
        return _finish(value, 'conclusion') if value else (None, 'missing')
    marker = markers[-1]
    tail = text[marker.end():].lstrip(' \t\r\n*')
    if marker.lastgroup == "box":
        value = _balanced_box(tail)
        if value and _ALTERNATIVE.search(value):
            return None, 'ambiguous_answer'
        if not value:
            return None, 'malformed_box'
        return _finish(_answer_value(value), 'box', tail[_box_end(tail):])
    if marker.lastgroup == 'hash' and not tail:
        value = _terminal_conclusion(text[:marker.start()], marked=True)
        return _finish(value, 'conclusion_before_empty_hash') if value else (None, 'empty_hash')
    value = _answer_value(tail.split('\n', 1)[0])
    return _finish(value, marker.lastgroup)


@lru_cache(maxsize=8192)
def _parse_answer(value):
    # The parser receives only the selected answer, never the response body.
    return parse(
        r"\boxed{" + value + "}",
        extraction_config=[LatexExtractionConfig()],
        fallback_mode="no_fallback",
        extraction_mode="first_match",
        parsing_timeout=2,
    )


def score_answer(response: str, ground_truth: str) -> dict:
    gold = _parse_answer(_clean(ground_truth))
    if not gold:
        raise ValueError(f"Cannot parse reference answer: {ground_truth!r}")
    answer, source = extract_final_answer(response)
    prediction = _parse_answer(answer) if answer else []
    correct = bool(prediction and verify(
        gold, prediction, strict=True, float_rounding=6,
        numeric_precision=15, timeout_seconds=2,
    ))
    status = ("contradictory_answer" if source == 'contradictory_answer' else "no_final_answer" if answer is None else "unparseable_answer" if not prediction
              else "correct" if correct else "incorrect")
    return {"answer": answer, "answer_source": source, "correct": correct, "status": status}


def compute_score(solution_str: str, ground_truth: str) -> float:
    return float(score_answer(solution_str, ground_truth)["correct"])
