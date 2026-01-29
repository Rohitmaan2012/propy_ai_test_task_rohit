# Bad Deed Validator (Paranoid OCR + LLM + Hard Validation)

This project demonstrates a "paranoid" workflow where an LLM can help clean up messy OCR text, but never gets to decide correctness. All high-stakes fields (dates, money, county/tax enrichment) are validated with deterministic code before a deed is accepted.

## What it does

Given a messy OCR-scanned deed text (hardcoded as required by the task), the script:
1. Extracts fields into a clean object using an LLM or a deterministic fallback.
2. Enriches the county name via fuzzy matching against a local `counties.json` to fetch `tax_rate`.
3. Validates critical invariants in code:
   - Date sanity: `Date Recorded` cannot be before `Date Signed`.
   - Money sanity: numeric `$...` must match the amount written in words.

If any check fails, the script rejects the deed with a specific error.

## Repo structure

- `bad_deed_validator.py` — main script (pipeline + validation)
- `counties.json` — reference county tax rates (required)
- `README.md`

## How extraction works (LLM is untrusted)

The script supports two modes:

### 1) Default mode (no API key needed)
Uses a deterministic regex-based extractor for this task's exact OCR string. This still represents the "extraction step", but it runs locally and deterministically.

### 2) OpenAI mode (optional)
Set env vars:

```bash
export LLM_PROVIDER=openai
export OPENAI_API_KEY="your_key"
export OPENAI_MODEL="gpt-4.1-mini"
```

Install the OpenAI client if needed:

```bash
pip install openai
```

## How to run

```bash
python3 bad_deed_validator.py
```

Expected behavior for the provided OCR text:
- It should reject the deed due to:
  - Recorded date before signed date.
  - Mismatch between numeric amount and amount in words.

## Notes on "paranoid" design

- LLM output is treated as untrusted input.
- All validations are performed with deterministic logic.
- County matching uses fuzzy scoring with a conservative confidence threshold.

## Reviewer questions

**What did you use to catch the date error, or did you rely on AI if the dates looked okay?**  
The LLM (or fallback extractor) is only used for field extraction. Date validity is enforced by deterministic code in `validate_dates`, which compares `date_recorded` and `date_signed` and raises a hard error if recorded precedes signed.

**How did you handle the "S. Clara" lookup?**  
County resolution uses a conservative fuzzy matcher plus a small alias map for common abbreviations. `"S. Clara"` is normalized and mapped deterministically to `"Santa Clara"` before fuzzy scoring, preventing accidental mislinks while keeping the system robust to OCR abbreviations.

**Is your code structured well?**  
The pipeline is explicitly staged: untrusted extraction → typed parsing → county enrichment → validations. Each stage is isolated in its own function with explicit error types, making it easier to audit and extend while keeping the validation logic deterministic.