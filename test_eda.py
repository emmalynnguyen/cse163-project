"""
Emmalyn Nguyen
CSE 163
Part 2 - Exploratory Data Analysis

This file does testing for eda.py.
"""

import pandas as pd


def test_data_load():
    """
    Tests that input files load and are not empty.
    """
    postings = pd.read_csv("data/postings.csv")
    companies = pd.read_csv("data/companies.csv")

    assert len(postings) > 0
    assert len(companies) > 0


def test_filtering():
    """
    Tests that filtering returns the correct
    number of product internships.
    """
    postings = pd.read_csv("data/postings.csv")

    product_jobs = postings[
        postings["title"].str.contains(
            "Product|UX|Design|PM",
            case=False,
            na=False
        )
    ]
    internships = product_jobs[
        product_jobs["title"].str.contains(
            "Intern",
            case=False,
            na=False
        )
    ]

    assert len(internships) == 156


def test_merge():
    """
    Tests that merging product internships with companies works.
    """
    postings = pd.read_csv("data/postings.csv")
    companies = pd.read_csv("data/companies.csv")

    product_jobs = postings[
        postings["title"].str.contains(
            "Product|UX|Design|PM",
            case=False,
            na=False
        )
    ]
    internships = product_jobs[
        product_jobs["title"].str.contains(
            "Intern",
            case=False,
            na=False
        )
    ]

    merged = internships.merge(companies, on="company_id")

    assert len(merged) > 0
    assert "name" in merged.columns


def main():
    test_data_load()
    test_filtering()
    test_merge()
    print("All tests passed.")


if __name__ == "__main__":
    main()
