"""
Lexical evaluation metrics: Exact Match, Normalized Exact Match, and Token Precision/Recall/F1.

Normalization preserves meaningful numeric values (decimals, negative signs, fractions),
dates, names, and units while normalizing case, whitespace, external punctuation, and
optional English articles.
"""

from __future__ import annotations

import ast
import math
import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

ENGLISH_ARTICLES = frozenset({"a", "an", "the"})

# Matches alphanumeric tokens, keeping internal decimals (7.5), fractions (1/6),
# negative numbers (-6), and hyphenated identifiers/dates (2024-03, syn-ack).
_TOKEN_PATTERN = re.compile(r"-?\d+(?:[./]\d+)*|[a-z0-9]+(?:[-'/][a-z0-9]+)*", re.IGNORECASE)


@dataclass(frozen=True)
class LexicalMetricsResult:
    """Structured lexical evaluation metrics for a single answer-reference pair."""

    exact_match: float
    normalized_exact_match: float
    token_precision: float
    token_recall: float
    token_f1: float
    generated_token_count: int
    reference_token_count: int
    common_token_count: int


def normalize_text(
    text: str,
    remove_articles: bool = True,
    strip_thousands_commas: bool = True,
) -> str:
    """
    Normalize text for fair lexical comparison without erasing numbers or units.

    Steps:
    1. Strip outer whitespace and lowercase.
    2. Optionally remove thousands-separator commas inside numbers (e.g., 1,000 -> 1000).
    3. Extract normalized tokens preserving decimals (7.5), fractions (1/6), signs (-6),
       and hyphenated words/dates.
    4. Optionally drop standalone English articles ('a', 'an', 'the').
    5. Rejoin tokens with single spaces.
    """
    cleaned = (text or "").strip().lower()
    if not cleaned:
        return ""

    if strip_thousands_commas:
        cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", cleaned)

    tokens = _TOKEN_PATTERN.findall(cleaned)
    if remove_articles:
        tokens = [tok for tok in tokens if tok not in ENGLISH_ARTICLES]

    return " ".join(tokens)


def tokenize_text(text: str, remove_articles: bool = False) -> List[str]:
    """
    Tokenize text into normalized lowercase lexical units.

    Retains numbers (including decimals, signs, and fractions), dates, names,
    and units while removing surrounding punctuation.
    """
    norm = normalize_text(text, remove_articles=remove_articles)
    return norm.split() if norm else []


def compute_exact_match(generated: str, reference: str) -> float:
    """
    Compute strict exact string match after stripping outer whitespace.

    Returns 1.0 if both strings are non-empty and identical, else 0.0.
    """
    gen = (generated or "").strip()
    ref = (reference or "").strip()
    if not gen or not ref:
        return 0.0
    return 1.0 if gen == ref else 0.0


def compute_normalized_exact_match(
    generated: str,
    reference: str,
    remove_articles: bool = True,
) -> float:
    """
    Compute exact match after normalization (case, whitespace, punctuation, articles).

    Returns 1.0 if normalized non-empty strings match, else 0.0.
    """
    norm_gen = normalize_text(generated, remove_articles=remove_articles)
    norm_ref = normalize_text(reference, remove_articles=remove_articles)
    if not norm_gen or not norm_ref:
        return 0.0
    return 1.0 if norm_gen == norm_ref else 0.0


def compute_token_f1_from_tokens(
    generated_tokens: Sequence[str],
    reference_tokens: Sequence[str],
) -> tuple[float, float, float, int]:
    """
    Compute multiset (bag-of-tokens) Precision, Recall, and F1.

    Using Counter intersection properly penalizes repeated tokens in generated answers.
    Returns (precision, recall, f1, common_count).
    """
    if not generated_tokens or not reference_tokens:
        return 0.0, 0.0, 0.0, 0

    gen_counts = Counter(generated_tokens)
    ref_counts = Counter(reference_tokens)
    common = sum((gen_counts & ref_counts).values())

    if common == 0:
        return 0.0, 0.0, 0.0, 0

    precision = common / len(generated_tokens)
    recall = common / len(reference_tokens)
    f1 = (2.0 * precision * recall) / (precision + recall)
    return (
        round(float(precision), 6),
        round(float(recall), 6),
        round(float(f1), 6),
        int(common),
    )


def compute_lexical_metrics(
    generated: str,
    reference: str,
    remove_articles: bool = True,
) -> LexicalMetricsResult:
    """Compute Exact Match, Normalized Exact Match, and Token Precision/Recall/F1."""
    em = compute_exact_match(generated, reference)
    nem = compute_normalized_exact_match(generated, reference, remove_articles=remove_articles)

    gen_tokens = tokenize_text(generated, remove_articles=remove_articles)
    ref_tokens = tokenize_text(reference, remove_articles=remove_articles)
    precision, recall, f1, common = compute_token_f1_from_tokens(gen_tokens, ref_tokens)

    return LexicalMetricsResult(
        exact_match=em,
        normalized_exact_match=nem,
        token_precision=precision,
        token_recall=recall,
        token_f1=f1,
        generated_token_count=len(gen_tokens),
        reference_token_count=len(ref_tokens),
        common_token_count=common,
    )


# ---------------------------------------------------------------------------
# Lightweight Deterministic Mathematical Expression Extraction & Equivalence
# ---------------------------------------------------------------------------

_SUPERSCRIPT_MAP = str.maketrans(
    {
        "⁰": "**0",
        "¹": "**1",
        "²": "**2",
        "³": "**3",
        "⁴": "**4",
        "⁵": "**5",
        "⁶": "**6",
        "⁷": "**7",
        "⁸": "**8",
        "⁹": "**9",
        "−": "-",
        "–": "-",
        "×": "*",
        "·": "*",
        "÷": "/",
    }
)

_SAFE_MATH_FUNCS: frozenset[str] = frozenset(
    {
        "sqrt", "abs", "log", "ln", "sin", "cos", "tan", "cot", "sec", "csc",
        "det", "exp", "sinh", "cosh", "tanh", "arcsin", "arccos", "arctan"
    }
)

_GREEK_LETTERS: frozenset[str] = frozenset(
    {
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
        "iota", "kappa", "lambda", "mu", "nu", "xi", "pi", "rho", "sigma",
        "tau", "upsilon", "phi", "chi", "psi", "omega"
    }
)


def _is_valid_math_identifier(name: str) -> bool:
    """Validate that an AST Name is a legitimate mathematical variable, function, or symbol."""
    lower = name.lower()
    if len(name) == 1 and name.isalpha():
        return True
    if lower in _SAFE_MATH_FUNCS:
        return True
    if lower in _GREEK_LETTERS:
        return True
    if re.fullmatch(r"[a-zA-Z]_?\d+", name):
        return True
    if lower in {"dx", "dy", "dt", "dz", "du", "dv"}:
        return True
    return False
_Monomial = Tuple[Tuple[str, int], ...]
_Poly = Dict[_Monomial, Fraction]


def _poly_add(a: _Poly, b: _Poly, sign: int = 1) -> _Poly:
    out: _Poly = dict(a)
    for mono, coeff in b.items():
        val = out.get(mono, Fraction(0)) + sign * coeff
        if val == 0:
            out.pop(mono, None)
        else:
            out[mono] = val
    return out


def _poly_mul(a: _Poly, b: _Poly) -> _Poly:
    out: _Poly = {}
    for m1, c1 in a.items():
        for m2, c2 in b.items():
            powers: Dict[str, int] = dict(m1)
            for var, exp in m2:
                powers[var] = powers.get(var, 0) + exp
            mono: _Monomial = tuple(sorted((v, p) for v, p in powers.items() if p != 0))
            val = out.get(mono, Fraction(0)) + c1 * c2
            if val == 0:
                out.pop(mono, None)
            else:
                out[mono] = val
    return out


def _poly_pow(base: _Poly, exp: int) -> _Poly:
    res: _Poly = {(): Fraction(1)}
    for _ in range(exp):
        res = _poly_mul(res, base)
    return res


def _ast_to_poly(node: ast.AST) -> Optional[_Poly]:
    if isinstance(node, ast.Expression):
        return _ast_to_poly(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        frac = Fraction(str(node.value)) if isinstance(node.value, float) else Fraction(int(node.value))
        return {} if frac == 0 else {(): frac}
    if isinstance(node, ast.Name):
        if node.id in _SAFE_MATH_FUNCS:
            return None
        return {((node.id, 1),): Fraction(1)}
    if isinstance(node, ast.UnaryOp):
        inner = _ast_to_poly(node.operand)
        if inner is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return inner
        if isinstance(node.op, ast.USub):
            return {m: -c for m, c in inner.items()}
        return None
    if isinstance(node, ast.BinOp):
        left = _ast_to_poly(node.left)
        right = _ast_to_poly(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return _poly_add(left, right, 1)
        if isinstance(node.op, ast.Sub):
            return _poly_add(left, right, -1)
        if isinstance(node.op, ast.Mult):
            return _poly_mul(left, right)
        if isinstance(node.op, ast.Div):
            # Support division by non-zero scalar constants
            if list(right.keys()) == [()]:
                denom = right[()]
                if denom == 0:
                    return None
                return {m: c / denom for m, c in left.items()}
            return None
        if isinstance(node.op, ast.Pow):
            if not right:
                return {(): Fraction(1)}
            if list(right.keys()) == [()] and right[()].denominator == 1 and 0 <= right[()].numerator <= 12:
                return _poly_pow(left, int(right[()].numerator))
            return None
    return None


def _eval_ast_numeric(node: ast.AST, env: Dict[str, float]) -> Optional[float]:
    if isinstance(node, ast.Expression):
        return _eval_ast_numeric(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name):
        return float(env[node.id]) if node.id in env else None
    if isinstance(node, ast.UnaryOp):
        val = _eval_ast_numeric(node.operand, env)
        if val is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return val
        if isinstance(node.op, ast.USub):
            return -val
        return None
    if isinstance(node, ast.BinOp):
        lval = _eval_ast_numeric(node.left, env)
        rval = _eval_ast_numeric(node.right, env)
        if lval is None or rval is None:
            return None
        if isinstance(node.op, ast.Add):
            return lval + rval
        if isinstance(node.op, ast.Sub):
            return lval - rval
        if isinstance(node.op, ast.Mult):
            return lval * rval
        if isinstance(node.op, ast.Div):
            return None if abs(rval) < 1e-12 else lval / rval
        if isinstance(node.op, ast.Pow):
            if abs(rval) > 20:
                return None
            try:
                res = lval ** rval
                if isinstance(res, complex) or not math.isfinite(res):
                    return None
                return float(res)
            except Exception:
                return None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1 and not node.keywords:
        arg = _eval_ast_numeric(node.args[0], env)
        if arg is None:
            return None
        fn = node.func.id
        if fn == "sqrt" and arg >= 0:
            return math.sqrt(arg)
        if fn == "abs":
            return abs(arg)
        if fn in {"log", "ln"} and arg > 0:
            return math.log(arg)
    return None


def normalize_math_expression(expr: str) -> str:
    """
    Normalize human/Markdown/LaTeX-lite math into a clean Python-parseable expression.

    If `expr` is an equation/assignment (`LHS = RHS`), returns the normalized RHS.
    """
    s = (expr or "").strip()
    if not s:
        return ""

    # Remove common LaTeX delimiters and spacing wrappers
    s = s.replace("$", "")
    s = re.sub(r"\\(?:left|right)\b", "", s)
    s = re.sub(r"\\(?:cdot|times)\b", "*", s)
    s = re.sub(r"\\div\b", "/", s)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
    s = s.replace(r"\(", "").replace(r"\)", "").replace(r"\[", "").replace(r"\]", "")
    s = s.translate(_SUPERSCRIPT_MAP)
    s = s.replace("^", "**")
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = s.strip().rstrip(".,;:")

    if "=" in s:
        s = s.rsplit("=", 1)[-1].strip()

    # Collapse spaces around operators and insert explicit multiplication cleanly
    s = re.sub(r"\s+", "", s)
    if not s:
        return ""

    # Protect known multi-char function names before implicit-mult expansion
    s = re.sub(r"(\d)([a-zA-Z(])", r"\1*\2", s)
    s = re.sub(r"\)([a-zA-Z0-9(])", r")*\1", s)
    # Single-letter variable before '(' -> x*(...); avoid breaking sqrt(...)
    s = re.sub(r"(?<![a-zA-Z_])([a-zA-Z])\(", r"\1*(", s)
    # Variable followed immediately by digits (rare shorthand like 4x3) -> 4*x*3
    s = re.sub(r"([a-zA-Z])(\d)", r"\1*\2", s)
    return s


def _parse_math_ast(expr: str) -> Optional[ast.Expression]:
    norm = normalize_math_expression(expr)
    if not norm or not re.search(r"[0-9a-zA-Z]", norm):
        return None
    if re.search(r"[^0-9a-zA-Z_+\-*/().]", norm):
        return None
    try:
        tree = ast.parse(norm, mode="eval")
    except SyntaxError:
        return None
    # Validate that all identifiers are legitimate math variables, functions, or symbols
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if not _is_valid_math_identifier(node.id):
                return None
    return tree


def math_expressions_equivalent(expr_a: str, expr_b: str) -> Optional[bool]:
    """
    Deterministically test mathematical equivalence of two expressions.

    Returns True if equivalent, False if provably non-equivalent, or None if
    either expression cannot be cleanly parsed.
    """
    tree_a = _parse_math_ast(expr_a)
    tree_b = _parse_math_ast(expr_b)
    if tree_a is None or tree_b is None:
        return None

    poly_a = _ast_to_poly(tree_a)
    poly_b = _ast_to_poly(tree_b)
    if poly_a is not None and poly_b is not None:
        return poly_a == poly_b

    vars_a = {n.id for n in ast.walk(tree_a) if isinstance(n, ast.Name) and n.id not in _SAFE_MATH_FUNCS}
    vars_b = {n.id for n in ast.walk(tree_b) if isinstance(n, ast.Name) and n.id not in _SAFE_MATH_FUNCS}
    if vars_a != vars_b:
        return False

    all_vars = sorted(vars_a)
    test_vectors = (
        {v: 1.7 + 0.31 * i for i, v in enumerate(all_vars)},
        {v: 2.9 + 0.47 * i for i, v in enumerate(all_vars)},
        {v: 4.3 + 0.19 * i for i, v in enumerate(all_vars)},
    )
    compared = 0
    for env in test_vectors:
        va = _eval_ast_numeric(tree_a, env)
        vb = _eval_ast_numeric(tree_b, env)
        if va is None or vb is None:
            continue
        compared += 1
        if abs(va - vb) > 1e-7 * max(1.0, abs(va), abs(vb)):
            return False
    return True if compared >= 2 else None


def _strip_leading_math_prose(segment: str) -> str:
    """Strip common English lead-in phrases before extracting a math expression."""
    cleaned = segment.strip()
    # Keep equation RHS if an '=' appears after prose
    if "=" in cleaned:
        lhs, rhs = cleaned.rsplit("=", 1)
        lhs_tail = lhs.strip().split()[-1] if lhs.strip() else ""
        # Preserve LHS identifier like "f'(x) = 12x^2 - 6" or take RHS cleanly
        return f"{lhs_tail} = {rhs.strip()}" if lhs_tail else rhs.strip()

    # Otherwise remove leading English words if followed by numbers/operators
    stripped = re.sub(
        r"^(?:the\s+(?:final\s+)?(?:answer|result|derivative|integral|sum|determinant|value|solution|remainder|probability)\s+(?:is|equals|=)\s*|"
        r"(?:therefore|thus|hence|so|equals|answer)\s*[:,]?\s*)+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    return stripped


def _looks_like_math_candidate(segment: str) -> bool:
    """Return True when a short segment appears to contain a mathematical formula or value."""
    s = segment.strip()
    if not s:
        return False
    has_digit = bool(re.search(r"\d", s))
    has_eq_or_op = bool(re.search(r"[=+\-*/^²³]", s))
    return has_digit or has_eq_or_op


def extract_final_math_expression(text: str) -> Optional[str]:
    """
    Extract the final complete mathematical expression from a response or reference.

    Scans from the end backward, skipping trailing truncated English prose fragments
    (e.g., ``So, the``) after a complete answer, while returning None if the final
    math candidate itself is syntactically broken/truncated mid-expression.
    """
    raw = (text or "").strip()
    if not raw:
        return None

    # First handle trailing parenthetical justification in concise references such as
    # "x = 64 (since 2^6 = 64)." or "The sum is 18 (using a / (1 - r)...)."
    trimmed_raw = re.sub(
        r"\s*\((?:since|where|using|with|because|from|for|out of|assuming)\b[^)]*\)\.?\s*$",
        "",
        raw,
        flags=re.IGNORECASE,
    ).strip()

    # Split into line and sentence segments; preserve order
    segments: List[str] = []
    for line in trimmed_raw.splitlines():
        line = line.strip()
        if not line:
            continue
        # Split prose sentences and clauses cleanly without breaking decimals (e.g. 3.14)
        parts = re.split(r"(?:\.(?!\d)\s+|;\s+)", line)
        for part in parts:
            p = part.strip()
            if p:
                segments.append(p)

    if not segments:
        return None

    # Walk backward from the end
    for seg in reversed(segments):
        # Explicit trailing prompt-prose fragment with no math/numbers -> skip
        if not _looks_like_math_candidate(seg):
            continue

        cleaned = seg.strip().rstrip(".,;:")
        if not cleaned:
            continue

        # 1. Direct parse of entire segment (e.g. "12x^2 - 6" or "-6 + 12x^2")
        if _parse_math_ast(cleaned) is not None:
            return normalize_math_expression(cleaned)

        # 2. Equation at tail: e.g. "f'(x) = 12x^2 - 6" or "y = 4x + 1"
        m_eq = re.search(
            r"([a-zA-Z_]'?\([a-zA-Z]\)\s*=\s*[a-zA-Z0-9_()+\-*/^²³\s.]+|[a-zA-Z]\s*=\s*[a-zA-Z0-9_()+\-*/^²³\s.]+)$",
            cleaned,
        )
        if m_eq:
            sub = m_eq.group(1).strip()
            if _parse_math_ast(sub) is not None:
                return normalize_math_expression(sub)

        # 3. Look after copula (is, equals, yields, gives, becomes) from right to left
        copula_matches = list(
            re.finditer(r"\b(?:is|equals|yields|gives|becomes)\s+(?:equal\s+to\s+)?", cleaned, flags=re.IGNORECASE)
        )
        for cm in reversed(copula_matches):
            after_copula = cleaned[cm.end():].strip().rstrip(".,;:")
            if _parse_math_ast(after_copula) is not None:
                return normalize_math_expression(after_copula)
            # If after_copula attempted a formula (operators or letters mixed with numbers) but failed,
            # do not fall through to bare trailing numbers from wrecked formulas.
            if re.search(r"[+\-*/^²³=]", after_copula) or re.search(r"[a-zA-Z].*\d|\d.*[a-zA-Z]", after_copula):
                return None

        # 4. Look after '=' sign from right to left (for chains A = B = C or multiple '=')
        if "=" in cleaned:
            rhs = cleaned.rsplit("=", 1)[-1].strip().rstrip(".,;:")
            if _parse_math_ast(rhs) is not None:
                return normalize_math_expression(rhs)
            if re.search(r"[+\-*/^²³]", rhs):
                return None

        # 5. Look for an embedded math sub-expression at the tail of the sentence
        # Only accept a lone trailing number if the segment has no broken/unparsed operators
        has_broken_ops = bool(re.search(r"[+\-*/^²³]", cleaned))
        tail_pat = (
            r"([a-zA-Z0-9_()\[\]{}+\-*/^²³.\s]+=\s*[a-zA-Z0-9_()+\-*/^²³.\s]+)$"
            if has_broken_ops
            else r"([a-zA-Z0-9_()\[\]{}+\-*/^²³.\s]+=\s*[a-zA-Z0-9_()+\-*/^²³.\s]+|-?\d+(?:\.\d+)?(?:/\d+)?)$"
        )
        tail_match = re.search(tail_pat, cleaned)
        if tail_match:
            sub = tail_match.group(1).strip()
            if _parse_math_ast(sub) is not None:
                return normalize_math_expression(sub)

        # The final math-containing segment failed to parse cleanly (e.g., broken/truncated formula
        # like "f'(x) = 12x^2 -" or malformed formula): do NOT walk backward past an attempted
        # formula containing mathematical operators or equality.
        if re.search(r"[+\-*/^²³=]", cleaned):
            return None

    return None
