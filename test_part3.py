"""
Emmalyn Nguyen
CSE 163
Part 3 - Final Report & Code

This file does testing for text_features.py and ml_classifier.py with
smaller datasets to quicker run time.
"""

import pandas as pd
from text_features import (
    _build_matcher, extract_keywords, count_keyword_matches
)
from ml_classifier import label_company_size, build_features


def test_extract_keywords_find_known_skill():
    """
    Tests that extract_keywords finds a skill that is present in the text.
    Checks case sensitivity.
    """
    matcher = _build_matcher(["SQL", "figma"])
    text = "This job requires SQL experience."
    found = extract_keywords(text, matcher)

    assert "sql" in found
    assert "figma" not in found


def test_extract_keywords_missing_text():
    """
    Tests that extract_keywords returns an empty set when
    the description is missing.
    """
    matcher = _build_matcher(["sql"])
    found = extract_keywords(float("nan"), matcher)

    assert found == set()


def test_count_keyword_matches():
    """
    Tests that count_keyword_matches counts the correct number of
    matches for each posting in the data frame.
    """
    df = pd.DataFrame({
        "description": [
            "Excel and communication skills are required.",
            "We use Figma and Sketch for prototyping.",
            None
        ]
    })
    counts, totals = count_keyword_matches(
        df, "description", ["excel", "figma", "communication"]
    )

    assert list(counts) == [2, 1, 0]
    assert totals["excel"] == 1
    assert totals["figma"] == 1
    assert totals["communication"] == 1


def test_label_company_size():
    """
    Tests that label_company_size correctly separates startups and
    large companies and returns None for medium sized companies and
    missing values.
    """
    assert label_company_size(1) == 0
    assert label_company_size(3) == 0
    assert label_company_size(5) == 1
    assert label_company_size(7) == 1
    assert label_company_size(4) is None
    assert label_company_size(float("nan")) is None


def test_build_features():
    """
    Tests that build_features returns a features data frame and labels
    the Series with the correct lengths. Drops rows with missing labels
    or medium sized company labels
    """
    merged = pd.DataFrame({
        "company_size": [1, 4, 7, None],
        "description_x": [
            "SQL and Excel required.",
            "Figma skills required.",
            "Looking for a leader with a GPA above 3.5.",
            "Prototyping and wireframing experirence."
        ],
        "formatted_experience_level": [
            "Internship", "Internship", "Entry level", "Internship"
        ]
    })
    features, labels = build_features(merged)

    assert len(features) == len(labels)
    assert len(features) == 2
    assert "skill_count" in features.columns
    assert "qualification_count" in features.columns


def main():
    test_extract_keywords_find_known_skill()
    test_extract_keywords_missing_text()
    test_count_keyword_matches()
    test_label_company_size()
    test_build_features()
    print("All tests passed!")


if __name__ == "__main__":
    main()
