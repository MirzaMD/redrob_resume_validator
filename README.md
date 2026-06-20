# Redrob Hackathon — Candidate Ranking System

Ranks the top 100 candidates from `candidates.jsonl` against the Senior AI Engineer
(Founding Team) job description, using a rule-based scorer over engineered features
— no LLM calls, no GPU, CPU-only.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

Runtime: ~2m20s on [your machine spec] for 100,000 candidates.

## Approach

Three-block weighted scorer (relevance 45%, depth 35%, availability 20%) computed
from structured profile features:

- **Relevance** — retrieval/ranking/LLM skill matches against the JD's explicit
  requirements, with a penalty for LLM skills that are framework-only (e.g.
  LangChain with no underlying embeddings/retrieval experience).
- **Depth** — years of experience, time at verified product companies vs.
  consulting-only firms, and job-description signals indicating genuine
  production ML work (vs. keyword-only skill lists).
- **Availability** — recency of activity, notice period, response rate,
  location fit, and open-to-work status.

A separate honeypot detector flags internally-impossible profiles (e.g. "expert"
skill proficiency with 0 months duration, career history duration mismatched
against stated years of experience, job date math that doesn't add up) and
excludes them from ranking entirely before scoring.

## Honeypot detection

[N] candidates flagged out of 100,000 (~0.0X%), via 7 independent checks — see
`detect_honeypot()` in `rank.py`.

## Known limitations

- Skill matching is exact-string / keyword-based rather than semantic; this is
  partly mitigated by the framework-only penalty and the production-ML-signal
  check on job descriptions, but a semantic matcher would catch more synonyms.
- Reasoning text is template-generated from computed features, not free-form —
  this is by design to satisfy the compute/no-LLM-call constraint, and keeps
  output grounded (no hallucination risk) at the cost of some phrasing variety.