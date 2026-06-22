# Resume Keyword Matcher

A Flask web app that compares a resume against a job description and reports a
**skill-coverage score** plus the matched and missing skills.

> **What this is, honestly:** a *rule-based* keyword matcher. It detects known
> tech skills by boundary-aware phrase search against a curated dictionary —
> there is no machine learning, no embeddings, and no semantic understanding.
> It's a clean full-stack + text-processing project; it is **not** an "AI" or
> "NLP" system, and the README/UI say so deliberately. (A semantic version
> using sentence embeddings is a natural next step — see Roadmap.)

## Features

- Upload a **PDF or TXT** resume, or paste text
- Paste a job description
- **Skill-coverage score**: of the skills the job asks for, how many the resume has
- **Matched** and **missing** skills, grouped by category
- Rules-based improvement **suggestions**
- Column-aware PDF extraction; clean error handling

## Setup

```bash
cd resume-keyword-matcher
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python app.py
# open http://localhost:5000
```

## Test

```bash
pytest -v
```

All 18 tests pass. They lock in the tricky cases: special-character skills
(`c++`, `c#`, `ci/cd`), multi-word and trigram skills (`machine learning`,
`natural language processing`), aliases (`postgres` → `postgresql`), the
skill-coverage score, and column-aware PDF ordering.

## How it works

1. **Extract text** — PDF (column-aware, via pdfplumber) or TXT.
2. **Detect skills** — each known skill is matched by a boundary-aware regex so
   `c++` is found but the bare `c` inside it is not, and trailing punctuation
   ("Node.js.") doesn't break the match. Aliases canonicalize variants
   (`sklearn` → `scikit-learn`).
3. **Compare** — `matched = resume ∩ job`, `missing = job − resume`.
4. **Score** — `coverage = |matched| / |job skills|`. Generic word overlap is
   deliberately kept *out* of the score (it made scores incomparable across
   postings); top keywords are shown separately for context.
5. **Suggest** — rules-based tips from the score and missing categories.

## Design decisions worth knowing (for interviews)

- **Phrase search, not token-set membership.** The old approach put skills
  through a tokenizer with a length filter, which silently destroyed `c++`,
  `c#`, `ci/cd`, and any 3-word skill. Searching for the whole phrase against
  lightly-normalized text handles special characters and multi-word skills
  uniformly.
- **Custom regex boundary `[a-z0-9+#]`.** Only `+`/`#` count as token chars, so
  `c` won't match inside `c++`, while `.` `/` `-` act as separators so
  "Python/Flask", "Python-based", and "Node.js." all match.
- **Curated aliases, not a global stemmer.** Stemming mangles tech terms
  (`redis` → `redi`, `kubernetes` → `kubernet`). Plural/variant aliases are
  added only where the base form is itself a known skill.
- **Skill coverage as the headline number.** Folding generic word frequency
  into the score made it depend on JD length and vocabulary — not comparable.
- **Column-aware PDF extraction.** Naive top-to-bottom extraction interleaves
  the two columns of a two-column resume, corrupting word adjacency; we split
  by the page midline (with a fallback guard for genuinely single-column pages).
- **Size cap + page cap.** A 5 MB upload cap bounds memory; a separate page cap
  bounds CPU (a small PDF can hold thousands of pages).

## Project layout

```
resume-keyword-matcher/
├── app.py                     # Flask server & routes
├── utils.py                   # text processing + skill matching (the core)
├── templates/index.html       # frontend
├── static/style.css           # styles
├── tests/test_utils.py        # 18 tests
├── sample_resume.txt          # test input
├── sample_job_description.txt # test input
└── requirements.txt
```

## What to tell recruiters (honest version)

"Built a full-stack Flask app that parses resumes (PDF/TXT) and computes a
skill-coverage score against a job description, using a curated tech-skill
dictionary with boundary-aware phrase matching (correctly handling terms like
`c++` and `ci/cd`) and column-aware PDF extraction. Rule-based, with a tested
text-processing pipeline (18 tests)."

## Roadmap

- [ ] **Semantic matching** with sentence embeddings (sentence-transformers),
      so "Postgres" matches "PostgreSQL" by meaning — this is what would make an
      "AI/NLP" label honest.
- [ ] Weight **Required vs Preferred** JD sections differently
- [ ] `.docx` resume support
- [ ] IDF-based keyword weighting instead of a hardcoded stopword list
