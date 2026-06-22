"""
utils.py — text processing and resume <-> job-description keyword matching.

This is a RULE-BASED keyword matcher, NOT an ML/AI system. It detects known
tech skills by boundary-aware phrase search against a curated dictionary, then
reports the overlap and gaps between a resume and a job description. There is
no model, no embeddings, and no learning.

Pipeline:
  1. Extract text from PDF (column-aware) or TXT
  2. Detect known skills via boundary-aware phrase search -- correctly handles
     "c++", "c#", "ci/cd", multi-word skills, and aliases (postgres->postgresql)
  3. Compare resume vs job skills -> matched / missing / coverage score
  4. Extract generic frequency keywords (for display only)
  5. Generate rules-based suggestions
"""

import io
import re
from collections import Counter

import pdfplumber


# ---------------------------------------------------------------------------
# STOPWORDS — common words plus job-posting boilerplate, removed before the
# generic-keyword frequency pass so filler doesn't pollute "top keywords".
# (Skill detection does NOT use this list; it uses the dictionary below.)
# ---------------------------------------------------------------------------
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "can", "need", "dare",
    "ought", "used", "it", "its", "this", "that", "these", "those", "i",
    "we", "you", "he", "she", "they", "me", "us", "him", "her", "them",
    "my", "our", "your", "his", "their", "what", "which", "who", "whom",
    "how", "when", "where", "why", "all", "both", "each", "few", "more",
    "most", "other", "some", "such", "no", "not", "only", "own", "same",
    "so", "than", "too", "very", "just", "because", "as", "until", "while",
    "about", "against", "between", "into", "through", "during", "before",
    "after", "above", "below", "up", "down", "out", "off", "over", "under",
    "again", "further", "then", "once", "also", "any", "etc", "s", "e",
    "r", "n", "t", "if", "including", "across", "within", "using",
    "ability", "experience", "knowledge", "work", "working", "strong",
    "excellent", "good", "great", "well", "must", "required", "preferred",
    "candidate", "position", "role", "team", "company", "looking", "seeking",
    "responsibilities", "qualifications", "skills", "plus",
    # --- job-posting boilerplate (added in review) ---
    "years", "year", "minimum", "ideal", "ideally", "passionate", "motivated",
    "self", "starter", "fast", "paced", "environment", "opportunity", "join",
    "help", "world", "class", "cutting", "edge", "best", "practices",
    "benefits", "perks", "salary", "compensation", "equal", "employer",
    "applicants", "hiring", "apply", "resume", "familiarity", "proficiency",
    "understanding", "passion", "eager", "willing", "ensure", "drive",
    "deliver", "contribute", "join", "build", "maintain", "develop",
}

# ---------------------------------------------------------------------------
# TECH SKILLS DICTIONARY — curated, grouped by category.
# ---------------------------------------------------------------------------
SKILL_CATEGORIES = {
    "Programming Languages": [
        "python", "java", "javascript", "typescript", "c", "c++", "c#",
        "ruby", "go", "rust", "swift", "kotlin", "scala", "r",
        "matlab", "php", "perl", "bash", "shell", "powershell",
    ],
    "Web Development": [
        "html", "css", "react", "angular", "vue", "nextjs", "nodejs",
        "express", "django", "flask", "fastapi", "spring", "rails",
        "bootstrap", "tailwind", "jquery", "graphql", "rest", "api",
        "restful", "soap", "webpack", "vite",
    ],
    "Data & AI/ML": [
        "machine learning", "deep learning", "natural language processing",
        "computer vision", "tensorflow", "pytorch", "keras", "scikit-learn",
        "pandas", "numpy", "scipy", "matplotlib", "seaborn",
        "jupyter", "data analysis", "data science", "statistics",
        "neural network", "llm", "transformers", "bert", "gpt",
        "reinforcement learning", "feature engineering", "model training",
    ],
    "Databases": [
        "sql", "mysql", "postgresql", "sqlite", "mongodb", "redis",
        "cassandra", "dynamodb", "oracle", "firebase", "elasticsearch",
        "nosql", "database", "orm", "sqlalchemy",
    ],
    "Cloud & DevOps": [
        "aws", "azure", "gcp", "google cloud", "docker", "kubernetes",
        "jenkins", "github actions", "ci/cd", "terraform", "ansible",
        "linux", "unix", "nginx", "apache", "heroku", "vercel", "netlify",
        "s3", "ec2", "lambda", "serverless", "microservices",
    ],
    "Tools & Practices": [
        "git", "github", "gitlab", "bitbucket", "jira", "agile", "scrum",
        "kanban", "tdd", "unit testing", "pytest", "jest", "postman",
        "swagger", "figma", "vs code", "intellij", "vim",
    ],
    "Soft Skills": [
        "communication", "teamwork", "leadership", "problem solving",
        "critical thinking", "collaboration", "time management",
        "adaptability", "creativity", "attention to detail",
    ],
}

# Map each dictionary skill back to its category (for grouping missing skills).
SKILL_TO_CATEGORY = {
    skill: category
    for category, skills in SKILL_CATEGORIES.items()
    for skill in skills
}

ALL_KNOWN_SKILLS = set(SKILL_TO_CATEGORY)

# Aliases canonicalize variants/abbreviations to a dictionary form, so "sklearn"
# and "scikit-learn" don't end up as two different things. Curated plural
# aliases are included ONLY where the base form is itself a known skill --
# deliberately NOT a global stemmer, which would mangle terms like redis->redi.
SKILL_ALIASES = {
    "sklearn": "scikit-learn",
    "golang": "go",
    "postgres": "postgresql",
    "js": "javascript",
    "ts": "typescript",
    "k8s": "kubernetes",
    "ml": "machine learning",
    "nlp": "natural language processing",
    "node": "nodejs",
    "node.js": "nodejs",
    "react.js": "react",
    "reactjs": "react",
    # curated plural aliases (base form is a known skill)
    "apis": "api",
    "databases": "database",
    "microservice": "microservices",
}


def _compile_skill_pattern(skill):
    """
    Build a regex that matches `skill` as a whole term.

    The boundary class is [a-z0-9+#] — alphanumerics plus '+' and '#', the two
    characters that are essentially always *part* of a tech token (c++, c#) and
    almost never separators. This stops the bare skill "c" from matching inside
    "c++" (the char after 'c' is '+', a boundary char) while the standard \\b
    can't (it doesn't fire after '+').

    We deliberately treat '.', '/', '-' as separators, NOT token characters, so
    that "Node.js." (trailing period), "Python/Flask", and "Python-based" all
    still match. Within-skill occurrences (node.js, ci/cd, scikit-learn) are
    matched literally by the escaped pattern, independent of this class.

    Known limitation: single/short skill names ("c", "r", "go") can over-match
    in prose like "C.S." or "go-getter". Acceptable for a gap-analysis tool.
    """
    escaped = re.escape(skill)
    boundary = r"[a-z0-9+#]"
    return re.compile(rf"(?<!{boundary}){escaped}(?!{boundary})")


# Search terms = dictionary skills plus alias keys. Patterns compiled once.
_SEARCH_TERMS = ALL_KNOWN_SKILLS | set(SKILL_ALIASES)
_SKILL_PATTERNS = {term: _compile_skill_pattern(term) for term in _SEARCH_TERMS}


# ---------------------------------------------------------------------------
# TEXT EXTRACTION
# ---------------------------------------------------------------------------

def _order_words_into_columns(words, page_width):
    """
    Re-order pdfplumber words so a two-column layout doesn't get blended.

    Naive top-to-bottom extraction interleaves the two columns at the same
    vertical position, corrupting word adjacency. We split words by the page
    midline and read each column top-to-bottom separately.

    Guard: if one side has very few words (< 20%), it's really single-column
    (e.g. a stray right-aligned date), so we fall back to plain reading order
    rather than slicing a single-column resume down the middle.

    `words` is a list of dicts with at least: text, x0, top.
    """
    if not words:
        return ""
    mid = page_width / 2
    left = [w for w in words if w["x0"] < mid]
    right = [w for w in words if w["x0"] >= mid]

    def reading_order(ws):
        ordered = sorted(ws, key=lambda w: (round(w["top"]), w["x0"]))
        return " ".join(w["text"] for w in ordered)

    if min(len(left), len(right)) < 0.2 * len(words):
        return reading_order(words)          # single column
    return reading_order(left) + "\n" + reading_order(right)


def extract_text_from_pdf(file_storage, max_pages=30):
    """
    Read a PDF uploaded via Flask and return its text, column-aware.

    Raises ValueError (handled in app.py as a 400) when the PDF has too many
    pages (a 5 MB file can hold thousands -> CPU abuse) or when no text can be
    extracted (a scanned/image-only PDF), so the user gets an honest message
    instead of a silent empty result.
    """
    file_bytes = file_storage.read()
    parts = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        if len(pdf.pages) > max_pages:
            raise ValueError(f"PDF has too many pages (limit is {max_pages}).")
        for page in pdf.pages:
            words = page.extract_words()
            parts.append(_order_words_into_columns(words, page.width))
    text = "\n".join(p for p in parts if p)
    if not text.strip():
        raise ValueError(
            "No text could be extracted — is this a scanned/image-only PDF?"
        )
    return text


def extract_text_from_txt(file_storage):
    """Read a .txt file, trying UTF-8 then falling back to latin-1."""
    raw_bytes = file_storage.read()
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return raw_bytes.decode("latin-1")


# ---------------------------------------------------------------------------
# TEXT CLEANING & TOKENIZATION  (used only for the generic-keyword pass)
# ---------------------------------------------------------------------------

def clean_text(text):
    """Lowercase, replace non-alphanumerics with spaces, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text):
    """Split cleaned text into words, dropping stopwords and very short tokens."""
    words = clean_text(text).split()
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


# ---------------------------------------------------------------------------
# SKILL DETECTION  (the corrected core)
# ---------------------------------------------------------------------------

def find_known_skills(text):
    """
    Detect known skills via boundary-aware phrase search, returning canonical
    skill names. Handles special characters (c++, ci/cd), multi-word skills
    (machine learning), and aliases (sklearn -> scikit-learn).
    """
    normalized = re.sub(r"\s+", " ", text.lower())
    found = set()
    for term, pattern in _SKILL_PATTERNS.items():
        if pattern.search(normalized):
            found.add(SKILL_ALIASES.get(term, term))   # store canonical form
    return found


def top_keywords(text, top_n=15):
    """Most frequent generic keywords for display (digits and stopwords removed)."""
    freq = Counter(tokenize(text))
    return [word for word, _ in freq.most_common(top_n) if not word.isdigit()]


# ---------------------------------------------------------------------------
# CORE ANALYSIS
# ---------------------------------------------------------------------------

def analyze(resume_text, job_text):
    """
    Compare a resume against a job description.

    The headline `match_score` is SKILL COVERAGE: of the known skills the job
    asks for, what fraction does the resume have? Generic word overlap is
    deliberately NOT folded into the score (it made scores incomparable across
    postings); top keywords are returned separately for display only.
    """
    resume_skills = find_known_skills(resume_text)
    job_skills = find_known_skills(job_text)

    matched = resume_skills & job_skills
    missing = job_skills - resume_skills

    # matched is a subset of job_skills, so this is always 0..100.
    match_score = round(100 * len(matched) / len(job_skills), 1) if job_skills else 0.0

    missing_by_category = {}
    for skill in sorted(missing):
        category = SKILL_TO_CATEGORY.get(skill, "Other")
        missing_by_category.setdefault(category, []).append(skill)

    return {
        "match_score": match_score,
        "matched_skills": sorted(matched),
        "missing_skills": sorted(missing),
        "missing_by_category": missing_by_category,
        "top_job_keywords": top_keywords(job_text),
        "suggestions": generate_suggestions(match_score, missing_by_category, missing),
        "resume_skill_count": len(resume_skills),
        "job_skill_count": len(job_skills),
    }


def generate_suggestions(score, missing_by_category, missing):
    """Rules-based, human-readable improvement tips based on the analysis."""
    tips = []

    if score < 30:
        tips.append(
            "Low skill coverage for this role. Tailor the resume to mirror the "
            "exact terminology in the posting, and add the missing skills below."
        )
    elif score < 60:
        tips.append(
            "Moderate coverage. Focus on adding the missing skills below and use "
            "the same terms the job post uses (e.g. 'PostgreSQL', not 'Postgres')."
        )
    else:
        tips.append(
            "Strong coverage. Fine-tune by quantifying achievements (e.g. "
            "'cut latency 40%') and backing every listed skill with an example."
        )

    if "Programming Languages" in missing_by_category:
        langs = ", ".join(missing_by_category["Programming Languages"][:4])
        tips.append(
            f"Languages in the posting you haven't listed: {langs}. Add them if "
            "you know them, or build a small project to demonstrate them."
        )
    if "Data & AI/ML" in missing_by_category:
        ml = ", ".join(missing_by_category["Data & AI/ML"][:4])
        tips.append(
            f"Missing AI/ML skills: {ml}. A focused project (even a Kaggle "
            "notebook) demonstrating these would strengthen the application."
        )
    if "Cloud & DevOps" in missing_by_category:
        tips.append(
            "Cloud/DevOps skills are missing. AWS, Docker, and CI/CD are highly "
            "valued — even a free-tier project or tutorial counts as exposure."
        )
    if "Databases" in missing_by_category:
        dbs = ", ".join(missing_by_category["Databases"][:3])
        tips.append(f"Add database experience with: {dbs}.")
    if "Web Development" in missing_by_category:
        tips.append(
            "Web development skills are expected. A portfolio project using the "
            "missing frameworks would help."
        )

    tips.append(
        "Use action verbs: 'Built', 'Designed', 'Optimized', 'Deployed' — avoid "
        "'was responsible for'."
    )
    tips.append(
        "Quantify everything: team size, performance gains, users served, time "
        "saved. Numbers make bullets memorable."
    )
    tips.append("Link an active GitHub profile and pin your best 3–4 repos.")
    return tips
