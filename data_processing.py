"""
Emmalyn Nguyen
CSE 163
Part 3 - Final Report & Code

This file loads and merges the LinkedIn postings and companies
datasets. Uses eda.py which loads, filters, and merges the data
for ml_classifier.py.
"""

import pandas as pd


def load_and_merge():
    """
    Loads postings.csv, companies.csv, and employee_counts.csv,
    filters Product Management and Design internship postings,
    and merges them.
    Returns the merged data frame.
    """
    postings = pd.read_csv("data/postings.csv")
    companies = pd.read_csv("data/companies.csv")
    employees = pd.read_csv("data/employee_counts.csv")

    product_jobs = postings[
        postings["title"].str.contains(
            "Product|UX|Design|PM", case=False, na=False
        )
    ]
    internships = product_jobs[
        product_jobs["title"].str.contains(
            "Intern", case=False, na=False
        )
    ]

    merged = internships.merge(companies, on="company_id")
    merged = merged.merge(employees, on="company_id")
    return merged
