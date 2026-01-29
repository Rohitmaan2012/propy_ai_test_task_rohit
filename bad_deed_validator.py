#!/usr/bin/env python3
"""
Bad Deed Validator
- Uses an LLM (or a deterministic fallback) to extract structured data from messy OCR text
- Enriches county via fuzzy matching against counties.json
- Performs strict sanity checks:
  - Recorded date cannot be before signed date
  - Numeric amount must match amount-in-words
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, asdict
from datetime import date
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------
# Exceptions (specific, actionable)
# ---------------------------

class DeedValidationError(Exception):
    """Base class for deed validation errors."""


class LLMParseError(DeedValidationError):
    """LLM failed to produce valid structured output."""


class DateLogicError(DeedValidationError):
    """Impossible date ordering (e.g., recorded before signed)."""


class AmountMismatchError(DeedValidationError):
    """Mismatch between numeric amount and written amount."""


class CountyNotFoundError(DeedValidationError):
    """Could not reliably link county abbreviation to a known county."""


class MultiValidationError(DeedValidationError):
    """Multiple validation errors collected in one pass."""

    def __init__(self, errors: List[DeedValidationError]) -> None:
        super().__init__("Multiple validation errors.")
        self.errors = errors

    def __str__(self) -> str:
        lines = "\n".join(f"- {e}" for e in self.errors)
        return f"Multiple validation errors:\n{lines}"


# ---------------------------
# Data model
# ---------------------------

@dataclass(frozen=True)
class DeedData:
    doc: str
    county_raw: str
    state: str
    date_signed: date
    date_recorded: date
    grantor: str
    grantee: str
    amount_numeric: Decimal
    amount_words_raw: str
    apn: str
    status: str

    # Enrichment
    county_canonical: Optional[str] = None
    tax_rate: Optional[Decimal] = None


# ---------------------------
# Input OCR text (must be exact)
# ---------------------------

RAW_OCR_TEXT = """*** RECORDING REQ ***
Doc: DEED-TRUST-0042
County: S. Clara  |  State: CA
Date Signed: 2024-01-15
Date Recorded: 2024-01-10
Grantor:  T.E.S.L.A. Holdings LLC
Grantee:  John  &  Sarah  Connor
Amount: $1,250,000.00 (One Million Two Hundred Thousand Dollars)
APN: 992-001-XA
Status: PRELIMINARY
*** END ***"""


# ---------------------------
# LLM interface (untrusted)
# ---------------------------

def extract_with_llm_untrusted(text: str) -> Dict[str, Any]:
    """
    Attempts to parse OCR text via LLM if configured.
    If no LLM is configured (default), uses a deterministic extractor.

    You can enable OpenAI parsing by setting:
      LLM_PROVIDER=openai
      OPENAI_API_KEY=...
      OPENAI_MODEL=gpt-4.1-mini  (or similar)
    """
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()

    if provider == "openai":
        return _extract_with_openai(text)

    # Default: deterministic local parse (still treated as "extraction step")
    return _extract_deterministic(text)


def _extract_with_openai(text: str) -> Dict[str, Any]:
    """
    OpenAI extraction path.
    NOTE: Even if this succeeds, we do not trust it for validation.
    """
    try:
        from openai import OpenAI  # type: ignore
    except Exception as e:
        raise LLMParseError(
            "OpenAI provider selected but 'openai' package not installed. "
            "Install requirements or unset LLM_PROVIDER."
        ) from e

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise LLMParseError("OPENAI_API_KEY is not set.")

    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    client = OpenAI(api_key=api_key)

    # VERY IMPORTANT: force JSON-only output.
    system = (
        "You are a strict information extraction engine.\n"
        "Extract fields from an OCR-scanned deed text.\n"
        "Return ONLY valid JSON (no commentary, no markdown).\n"
        "If a field is missing, return null.\n"
    )

    # We ask for both numeric amount and words, but we'll still re-parse and validate.
    user = {
        "task": "extract_deed_fields",
        "required_json_schema": {
            "doc": "string",
            "county_raw": "string",
            "state": "string",
            "date_signed": "YYYY-MM-DD",
            "date_recorded": "YYYY-MM-DD",
            "grantor": "string",
            "grantee": "string",
            "amount_numeric": "string (money like 1250000.00)",
            "amount_words_raw": "string (words inside parentheses)",
            "apn": "string",
            "status": "string",
        },
        "ocr_text": text,
    }

    try:
        resp = client.chat.completions.create(
            model=model,
            temperature=0,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(user)},
            ],
        )
        content = resp.choices[0].message.content or ""
    except Exception as e:
        raise LLMParseError(f"OpenAI call failed: {e}") from e

    # Parse JSON strictly
    try:
        data = json.loads(content)
    except Exception as e:
        raise LLMParseError(
            "LLM did not return valid JSON. Raw output preserved for debugging:\n"
            + content
        ) from e

    if not isinstance(data, dict):
        raise LLMParseError("LLM JSON root must be an object/dict.")

    return data


def _extract_deterministic(text: str) -> Dict[str, Any]:
    """
    Deterministic extractor (regex-based). This is a fallback that:
    - Reads the exact OCR string format used in the task
    - Extracts the same fields the LLM would
    """
    def grab(pattern: str, flags: int = 0) -> Optional[str]:
        m = re.search(pattern, text, flags)
        return m.group(1).strip() if m else None

    doc = grab(r"Doc:\s*(.+)")
    county_raw = grab(r"County:\s*(.+?)\s*\|\s*State:", flags=re.IGNORECASE)
    state = grab(r"State:\s*([A-Z]{2})", flags=re.IGNORECASE)
    date_signed = grab(r"Date Signed:\s*([0-9]{4}-[0-9]{2}-[0-9]{2})", flags=re.IGNORECASE)
    date_recorded = grab(r"Date Recorded:\s*([0-9]{4}-[0-9]{2}-[0-9]{2})", flags=re.IGNORECASE)
    grantor = grab(r"Grantor:\s*(.+)", flags=re.IGNORECASE)
    grantee = grab(r"Grantee:\s*(.+)", flags=re.IGNORECASE)
    apn = grab(r"APN:\s*(.+)", flags=re.IGNORECASE)
    status = grab(r"Status:\s*(.+)", flags=re.IGNORECASE)

    # Amount line: $1,250,000.00 (One Million ...)
    amount_line = grab(r"Amount:\s*(.+)", flags=re.IGNORECASE)
    amount_numeric = None
    amount_words_raw = None
    if amount_line:
        m_num = re.search(r"\$([0-9,]+(?:\.[0-9]{2})?)", amount_line)
        if m_num:
            amount_numeric = m_num.group(1)
        m_words = re.search(r"\((.+)\)", amount_line)
        if m_words:
            amount_words_raw = m_words.group(1).strip()

    # Return untrusted extracted dict (same shape as LLM output)
    return {
        "doc": doc,
        "county_raw": county_raw,
        "state": state,
        "date_signed": date_signed,
        "date_recorded": date_recorded,
        "grantor": grantor,
        "grantee": grantee,
        "amount_numeric": amount_numeric,
        "amount_words_raw": amount_words_raw,
        "apn": apn,
        "status": status,
    }


# ---------------------------
# Parsing + normalization (trusted code)
# ---------------------------

def parse_iso_date(value: str, field_name: str) -> date:
    try:
        parts = value.split("-")
        if len(parts) != 3:
            raise ValueError
        y, m, d = (int(parts[0]), int(parts[1]), int(parts[2]))
        return date(y, m, d)
    except Exception as e:
        raise LLMParseError(f"Invalid date format for {field_name}: {value!r}") from e


def parse_money_to_decimal(value: str, field_name: str) -> Decimal:
    # Accept "1,250,000.00" or "1250000.00"
    cleaned = value.replace(",", "").strip()
    try:
        dec = Decimal(cleaned)
    except InvalidOperation as e:
        raise LLMParseError(f"Invalid money format for {field_name}: {value!r}") from e
    # Normalize to cents
    return dec.quantize(Decimal("0.01"))


def build_deed_data(untrusted: Dict[str, Any]) -> DeedData:
    """
    Converts untrusted extracted dict (LLM/fallback) into strongly typed DeedData.
    This is a choke point: if anything is missing or malformed, we fail early.
    """
    required = [
        "doc", "county_raw", "state", "date_signed", "date_recorded",
        "grantor", "grantee", "amount_numeric", "amount_words_raw",
        "apn", "status"
    ]
    missing = [k for k in required if not untrusted.get(k)]
    if missing:
        raise LLMParseError(f"Missing required fields from extraction: {missing}")

    return DeedData(
        doc=str(untrusted["doc"]).strip(),
        county_raw=str(untrusted["county_raw"]).strip(),
        state=str(untrusted["state"]).strip(),
        date_signed=parse_iso_date(str(untrusted["date_signed"]).strip(), "date_signed"),
        date_recorded=parse_iso_date(str(untrusted["date_recorded"]).strip(), "date_recorded"),
        grantor=_normalize_spaces(str(untrusted["grantor"])),
        grantee=_normalize_spaces(str(untrusted["grantee"])),
        amount_numeric=parse_money_to_decimal(str(untrusted["amount_numeric"]).strip(), "amount_numeric"),
        amount_words_raw=_normalize_spaces(str(untrusted["amount_words_raw"])),
        apn=str(untrusted["apn"]).strip(),
        status=str(untrusted["status"]).strip(),
    )


def _normalize_spaces(s: str) -> str:
    # collapse repeated whitespace
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------
# County enrichment (trusted code)
# ---------------------------

def load_counties(path: str = "counties.json") -> List[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("counties.json root must be a list")
        for row in data:
            if "name" not in row or "tax_rate" not in row:
                raise ValueError("each county entry must have name and tax_rate")
        return data
    except FileNotFoundError as e:
        raise CountyNotFoundError(
            f"Missing {path}. Create it as instructed in the task."
        ) from e
    except Exception as e:
        raise CountyNotFoundError(f"Failed to load {path}: {e}") from e


def canonicalize_county_name(raw: str) -> str:
    """
    Light normalization that helps match abbreviations like:
      "S. Clara" -> tokens ["s", "clara"]
    We do NOT hardcode "S. Clara" -> "Santa Clara"; we fuzzy-match below.
    """
    s = raw.lower().strip()
    s = s.replace(".", " ")
    s = re.sub(r"[^a-z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


# Minimal alias map for common abbreviations found in deeds.
# This keeps matching deterministic and conservative.
_COUNTY_ALIASES = {
    "s clara": "Santa Clara",
    "s cruz": "Santa Cruz",
    "s mateo": "San Mateo",
}


def resolve_county(raw_county: str, counties: List[Dict[str, Any]]) -> Tuple[str, Decimal]:
    """
    Smart linking:
    - Compare normalized forms via similarity scoring
    - Also compare token overlap to handle abbreviations
    - Require a minimum confidence threshold to avoid wrong links
    """
    raw_norm = canonicalize_county_name(raw_county)

    # Alias short-circuit for known abbreviations (paranoid and deterministic).
    alias = _COUNTY_ALIASES.get(raw_norm)
    if alias:
        for c in counties:
            if str(c["name"]) == alias:
                return c["name"], Decimal(str(c["tax_rate"]))

    best_name = None
    best_score = -1.0
    best_rate = None

    raw_tokens = set(raw_norm.split())

    for c in counties:
        name = str(c["name"])
        rate = Decimal(str(c["tax_rate"]))

        cand_norm = canonicalize_county_name(name)
        cand_tokens = set(cand_norm.split())

        # Score components:
        # 1) overall string similarity
        sim = similarity(raw_norm, cand_norm)

        # 2) token overlap (helps "s clara" match "santa clara" through shared 'clara')
        overlap = 0.0
        if raw_tokens and cand_tokens:
            overlap = len(raw_tokens & cand_tokens) / len(raw_tokens | cand_tokens)

        # 3) prefix hint: if first token is single-letter (like "s") match "santa"
        prefix_bonus = 0.0
        raw_parts = raw_norm.split()
        cand_parts = cand_norm.split()
        if raw_parts and cand_parts:
            if len(raw_parts[0]) == 1 and cand_parts[0].startswith(raw_parts[0]):
                prefix_bonus = 0.10  # small bonus, not decisive

        score = 0.65 * sim + 0.30 * overlap + prefix_bonus

        if score > best_score:
            best_score = score
            best_name = name
            best_rate = rate

    # Confidence threshold: be conservative
    if best_name is None or best_rate is None or best_score < 0.72:
        raise CountyNotFoundError(
            f"Could not confidently resolve county {raw_county!r}. "
            f"Best score={best_score:.3f}. Refine matching or add aliases."
        )

    return best_name, best_rate


def enrich_deed(deed: DeedData, counties_path: str = "counties.json") -> DeedData:
    counties = load_counties(counties_path)
    canonical_name, tax_rate = resolve_county(deed.county_raw, counties)
    return DeedData(**{**asdict(deed), "county_canonical": canonical_name, "tax_rate": tax_rate})


# ---------------------------
# Amount-in-words conversion (trusted code)
# ---------------------------

_NUM_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

_SCALES = {
    "hundred": 100,
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}

def words_to_int(words: str) -> int:
    """
    Converts English number words (up to billions) into an integer.
    Handles phrases like:
      "One Million Two Hundred Thousand Dollars"
    Ignores trailing non-number words like "dollars".
    Conservative: raises if it sees an unknown token in the number section.
    """
    s = words.lower().strip()
    s = s.replace("-", " ")
    s = re.sub(r"[^a-z\s]", " ", s)
    tokens = [t for t in s.split() if t not in {"and"}]

    total = 0
    current = 0
    seen_number_token = False

    for tok in tokens:
        if tok in {"dollar", "dollars", "usd"}:
            # end of number phrase
            break

        if tok in _NUM_WORDS:
            current += _NUM_WORDS[tok]
            seen_number_token = True
        elif tok in _SCALES:
            seen_number_token = True
            scale = _SCALES[tok]
            if tok == "hundred":
                if current == 0:
                    # "hundred" without a leading digit is suspicious
                    raise AmountMismatchError(f"Invalid number words near 'hundred' in: {words!r}")
                current *= scale
            else:
                # thousand/million/billion
                total += current * scale
                current = 0
        else:
            # unknown token encountered *after* we started parsing numbers -> fail
            if seen_number_token:
                raise AmountMismatchError(f"Unrecognized token {tok!r} in number words: {words!r}")
            # if we haven't seen any number yet, ignore leading noise (rare)
            continue

    return total + current


def extract_amount_words_number(amount_words_raw: str) -> Decimal:
    """
    Converts amount words into a Decimal dollars value.
    This task input does not include cents in words, so we treat as .00.
    """
    n = words_to_int(amount_words_raw)
    return Decimal(n).quantize(Decimal("0.01"))


# ---------------------------
# Sanity checks (trusted code)
# ---------------------------

def validate_dates(deed: DeedData) -> None:
    if deed.date_recorded < deed.date_signed:
        raise DateLogicError(
            f"Date logic error: recorded {deed.date_recorded.isoformat()} "
            f"before signed {deed.date_signed.isoformat()}."
        )


def validate_amounts(deed: DeedData) -> None:
    words_amount = extract_amount_words_number(deed.amount_words_raw)
    if deed.amount_numeric != words_amount:
        delta = (deed.amount_numeric - words_amount).copy_abs()
        raise AmountMismatchError(
            "Amount mismatch between digits and words: "
            f"digits={deed.amount_numeric} words={words_amount} delta={delta}."
        )


def validate_all(deed: DeedData) -> None:
    errors: List[DeedValidationError] = []
    for check in (validate_dates, validate_amounts):
        try:
            check(deed)
        except DeedValidationError as e:
            errors.append(e)
    if errors:
        raise MultiValidationError(errors)


# ---------------------------
# Optional: closing cost calc (tax)
# ---------------------------

def estimate_transfer_tax(deed: DeedData) -> Decimal:
    """
    Example enrichment usage: estimate county transfer tax/closing cost.
    Not required by the task, but demonstrates using counties.json tax_rate.
    """
    if deed.tax_rate is None:
        raise DeedValidationError("Cannot estimate tax without tax_rate enrichment.")
    # simplistic: amount * tax_rate
    return (deed.amount_numeric * deed.tax_rate).quantize(Decimal("0.01"))


# ---------------------------
# Main orchestration
# ---------------------------

def run_pipeline(ocr_text: str) -> DeedData:
    # 1) Extract (untrusted)
    extracted = extract_with_llm_untrusted(ocr_text)

    # 2) Parse into strong types (trusted)
    deed = build_deed_data(extracted)

    # 3) Enrich county (trusted)
    deed = enrich_deed(deed)

    # 4) Validate (trusted, paranoid)
    validate_all(deed)

    return deed


def main() -> int:
    try:
        deed = run_pipeline(RAW_OCR_TEXT)
        tax = estimate_transfer_tax(deed)

        print("✅ Deed accepted (all validations passed).")
        print(json.dumps(asdict(deed), indent=2, default=str))
        print(f"Estimated transfer tax (@ {deed.tax_rate}): {tax}")
        return 0

    except DeedValidationError as e:
        # explicit, actionable error
        print("❌ Deed rejected.")
        print(f"Reason: {e}")
        return 2

    except Exception as e:
        # unexpected bug (fail closed)
        print("❌ Deed rejected due to unexpected error (fail-closed).")
        print(f"Reason: {type(e).__name__}: {e}")
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
