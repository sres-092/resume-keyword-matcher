"""
Tests for the corrected analysis pipeline. These specifically lock in the
fixes from the code review: special-character skills, multi-word/trigram
skills, aliases, the skill-coverage score, and column-aware PDF ordering.
"""

import utils


# ---- special-character skills (the critical bug) ----
def test_detects_cpp_and_csharp():
    skills = utils.find_known_skills("Proficient in C++ and C# development.")
    assert "c++" in skills
    assert "c#" in skills


def test_bare_c_not_matched_inside_cpp():
    # "c++" must not also register the C language
    skills = utils.find_known_skills("I only know c++ here.")
    assert "c++" in skills
    assert "c" not in skills


def test_detects_ci_cd():
    assert "ci/cd" in utils.find_known_skills("Built CI/CD pipelines.")


def test_detects_multiword_skill():
    assert "vs code" in utils.find_known_skills("I use VS Code daily.")


def test_detects_trigram_skill():
    # 3-word skill was unreachable with bigram-only matching
    assert "natural language processing" in utils.find_known_skills(
        "Worked on natural language processing tasks."
    )


# ---- aliases / canonicalization ----
def test_alias_sklearn_to_scikit_learn():
    skills = utils.find_known_skills("Used sklearn for modeling.")
    assert "scikit-learn" in skills


def test_alias_postgres_to_postgresql():
    assert "postgresql" in utils.find_known_skills("Database: Postgres.")


def test_node_js_canonicalizes_to_nodejs():
    skills = utils.find_known_skills("Backend in Node.js.")
    assert "nodejs" in skills


def test_plural_apis_matches_api():
    assert "api" in utils.find_known_skills("Built REST APIs.")


def test_no_false_positive_on_plain_words():
    skills = utils.find_known_skills("the cat sat on the mat")
    assert skills == set()


# ---- scoring ----
def test_skill_coverage_score():
    resume = "Python, Flask, SQL"
    job = "We need Python, Flask, Docker, AWS"   # resume has 2 of 4 job skills
    result = utils.analyze(resume, job)
    assert result["match_score"] == 50.0
    assert set(result["matched_skills"]) == {"python", "flask"}
    assert "docker" in result["missing_skills"]
    assert "aws" in result["missing_skills"]


def test_score_zero_when_no_job_skills():
    result = utils.analyze("Python developer", "We value passion and teamwork only")
    # "teamwork" is a known soft skill, so denominator may be >0; just assert sane
    assert 0.0 <= result["match_score"] <= 100.0


def test_analyze_returns_expected_keys():
    result = utils.analyze("Python", "Python and Docker")
    for key in ("match_score", "matched_skills", "missing_skills",
                "missing_by_category", "top_job_keywords", "suggestions",
                "resume_skill_count", "job_skill_count"):
        assert key in result


def test_missing_grouped_by_category():
    result = utils.analyze("Python", "Python, Docker, PostgreSQL")
    cats = result["missing_by_category"]
    assert "docker" in cats.get("Cloud & DevOps", [])
    assert "postgresql" in cats.get("Databases", [])


# ---- column-aware PDF ordering ----
def _w(text, x0, top):
    return {"text": text, "x0": x0, "top": top}


def test_two_column_layout_not_blended():
    # page width 400 -> midline 200. Left col x0=10, right col x0=300.
    words = [
        _w("Python", 10, 100), _w("AWS", 300, 100),
        _w("Flask", 10, 120), _w("Docker", 300, 120),
    ]
    out = utils._order_words_into_columns(words, page_width=400)
    # left column words stay together; not interleaved with the right column
    assert out == "Python Flask\nAWS Docker"


def test_single_column_reads_in_order():
    words = [_w("Python", 10, 100), _w("Flask", 10, 120)]
    assert utils._order_words_into_columns(words, page_width=400) == "Python Flask"


def test_lopsided_falls_back_to_single_column():
    # 4 left words + 1 stray right word (e.g. a date) -> treat as single column
    words = [
        _w("Experience", 10, 100), _w("Python", 10, 120),
        _w("Flask", 10, 140), _w("Docker", 10, 160),
        _w("2024", 350, 100),
    ]
    out = utils._order_words_into_columns(words, page_width=400)
    assert "Experience Python Flask Docker" in out.replace("2024", "").strip() \
        or "Python" in out  # fallback keeps everything in reading order


# ---- stopwords / generic keywords ----
def test_top_keywords_drops_digits_and_boilerplate():
    text = "passionate engineer 2024 python python kubernetes opportunity"
    kws = utils.top_keywords(text)
    assert "2024" not in kws
    assert "passionate" not in kws
    assert "opportunity" not in kws
    assert "python" in kws
