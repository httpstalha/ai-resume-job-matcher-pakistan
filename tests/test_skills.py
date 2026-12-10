"""Skill extraction: aliases, word boundaries, catalogue."""

from __future__ import annotations

from resume_job_matcher.skills import (
    SKILLS,
    extract_skills,
    skill_catalog,
    skill_category,
)


def test_extracts_canonical_skills():
    skills = extract_skills("I know Python, SQL and Git.")
    assert {"python", "sql", "git"} <= skills


def test_alias_ml_maps_to_machine_learning():
    assert "machine learning" in extract_skills("2 years in ML and GenAI")


def test_alias_js_maps_to_javascript():
    assert "javascript" in extract_skills("Strong JS and ReactJS skills")


def test_alias_ms_excel_maps_to_excel():
    assert "excel" in extract_skills("Expert in MS Excel and MS Word")


def test_word_boundary_ml_not_inside_html():
    skills = extract_skills("I build pages with HTML and CSS")
    assert "html" in skills
    assert "machine learning" not in skills


def test_word_boundary_java_not_inside_javascript():
    skills = extract_skills("JavaScript developer")
    assert "javascript" in skills
    assert "java" not in skills


def test_java_detected_on_its_own():
    assert "java" in extract_skills("Java and Spring backend developer")


def test_special_character_skills():
    skills = extract_skills("C++, C# and Node.js experience")
    assert {"c++", "c#", "node.js"} <= skills


def test_multiword_skills():
    skills = extract_skills("digital marketing, social media marketing and SEO")
    assert {"digital marketing", "social media marketing", "seo"} <= skills


def test_case_insensitive():
    assert "python" in extract_skills("PYTHON DEVELOPER")


def test_empty_text_has_no_skills():
    assert extract_skills("") == set()
    assert extract_skills("hardworking and punctual person") == set()


def test_catalogue_covers_dictionary_and_is_sorted():
    catalog = skill_catalog()
    assert len(catalog) == len(SKILLS)
    keys = [(c["category"], c["skill"]) for c in catalog]
    assert keys == sorted(keys)


def test_skill_category_known_and_unknown():
    assert skill_category("python") == "programming"
    assert skill_category("not-a-skill") == "other"
