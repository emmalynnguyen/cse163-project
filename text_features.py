"""
Emmalyn Nguyen
CSE 163
Part 3 - Final Report & Code

This file searches through job posting descriptions and looks for
technical skills, softskills, and other qualifications by using
keywords and phrases.
"""

import pandas as pd
import spacy
from spacy.matcher import PhraseMatcher

TECHNICAL_SKILLS = [
    "sql", "excel", "figma", "prototyping", "wireframing",
    "python", "jira", "a/b testing", "analytics", "tableau",
    "user research", "ux research", "ux design", "ui design",
    "agile", "scrum", "product roadmap", "product strategy"
]

SOFT_SKILLS = [
    "communication", "collaboration", "teamwork", "adaptability",
    "problem solving", "critical thinking", "creativity",
    "leadership", "time management", "empathy", "collaboration",
    "presentation", "conflict resolution"
]

QUALIFICATIONS = [
    "bachelor's degree", "master's degree", "phd", "major",
    "certification", "experience", "portfolio", "internship",
    "gpa", "coursework", "graduation", "capstone", "research",
    "resume", "cover letter"
]

nlp = spacy.load("en_core_web_sm")


def _build_matcher(keyword_list):
    """
    Builds a spaCy PhraseMatcher that finds each keyword in the given
    list, and matches them case-insensitively to the job posting
    descriptions.
    Returns the matcher object.
    """
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    patterns = [nlp.make_doc(text) for text in keyword_list]
    matcher.add("KEYWORDS", patterns)
    return matcher


def extract_keywords(text, matcher):
    """
    Uses the given matcher to find all keywords in the given text.
    Returns a set of matched keyword phrases that was found.
    Returns an empty set if the text is missing, for postings
    with no description.
    """
    if not isinstance(text, str):
        return set()
    doc = nlp(text)
    matches = matcher(doc)
    found = set()
    for match_id, start, end in matches:
        found.add(doc[start:end].text.lower())

    return found


def count_keyword_matches(df, column, keyword_list):
    """
    Counts the numebr of matched keywords for each row in the
    given column of the given data frame based on the keyword list.
    Returns boths, a series with the count of matched keywords,
    and returns a dictionary with the numebr of postings mentioning
    each keyword.
    """
    matcher = _build_matcher(keyword_list)
    total = {keyword: 0 for keyword in keyword_list}
    counts_per_row = []
    for text in df[column]:
        found = extract_keywords(text, matcher)
        counts_per_row.append(len(found))
        for keyword in found:
            total[keyword] += 1

    return pd.Series(counts_per_row, index=df.index), total


def main():
    from data_processing import load_and_merge
    merged = load_and_merge()

    # Research question 1
    technical_counts, technical_total = count_keyword_matches(
        merged, "description_x", TECHNICAL_SKILLS
    )
    soft_counts, soft_total = count_keyword_matches(
        merged, "description_x", SOFT_SKILLS
    )
    print("Technical Skills Counts: ", technical_total)
    print("Soft Skills Counts: ", soft_total)

    # Research question 2
    qualification_counts, qualification_total = count_keyword_matches(
        merged, "description_x", QUALIFICATIONS
    )
    print("Qualifications Counts: ", qualification_total)


if __name__ == "__main__":
    main()
