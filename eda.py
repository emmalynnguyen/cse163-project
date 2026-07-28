"""
Emmalyn Nguyen
CSE 163
Part 2 - Exploratory Data Analysis

This file does exploratory data analysis on job postings,
companies, and employees using kaggle datasets.
This file ises the pandas and matplotlib libraries
to find trends and patterns of the data.

"""

import pandas as pd
import matplotlib.pyplot as plt


def main():
    # load datasets:
    postings = pd.read_csv("data/postings.csv")
    companies = pd.read_csv("data/companies.csv")
    employees = pd.read_csv("data/employee_counts.csv")
    companies_sorted = pd.read_csv("data/companies_sorted.csv")

    # dataset sizes:
    print("postings: ", postings.shape)
    print("companies: ", companies.shape)
    print("employees: ", employees.shape)
    print("companies_sorted ", companies_sorted.shape)
    print()

    # missing values
    print("postings: ", postings.isnull().sum())
    print()
    print("companies: ", companies.isnull().sum())
    print()
    print("employees: ", employees.isnull().sum())
    print()
    print("companies_sorted ", companies_sorted.isnull().sum())
    print()

    # filter product internship postings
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

    print("Product Internships: ", internships.shape)
    print()

    # summary of variables of interest
    print(employees["employee_count"].describe())
    print()
    print(internships["formatted_experience_level"].value_counts())
    print()

    # merged dataset
    merged = internships.merge(
        companies,
        on="company_id",
    )

    merged = merged.merge(
        employees,
        on="company_id"
    )

    print("Merged: ", merged.shape)
    print()
    print(merged.isnull().sum())
    print()
    print(merged["employee_count"].describe())
    print()
    print(merged["company_size"].value_counts())

    # visuals
    # visual 1: experience levels of product internships
    experience_counts = internships[
        "formatted_experience_level"].value_counts()
    experience_counts.plot(kind="bar")
    plt.title("Experience Levels of Product Internships")
    plt.xlabel("Experience Level")
    plt.ylabel("Number of Postings")
    plt.tight_layout()
    plt.savefig("experience_levels.png")

    # visual 2:employee count
    companies["company_size"].value_counts().sort_index().plot(kind="bar")
    plt.title("Company Size")
    plt.xlabel("Company Size")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("company_sizes.png")


if __name__ == "__main__":
    main()
