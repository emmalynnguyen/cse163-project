# CSE163 Final Project: What Makes a Competitive Candidate for Product Management and Product Design Internships?

**Author:** Emmalyn Nguyen

## Downloads

```bash
pip install pandas matplotlib scikit-learn spacy
python -m spacy download en_core_web_sm
```

Download the datasets and move CSV files to a folder named "data" in the same folder as the python files.

- `postings.csv`, `companies.csv`, `employee_counts.csv` from [LinkedIn Job Postings](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings/data)
- `companies_sorted.csv` from [7+ Million Company Dataset](https://www.kaggle.com/datasets/peopledatalabssf/free-7-million-company-dataset)

## File Descriptions

- **eda.py** — Loads all four datasets, prints dataset sizes and missing-value counts, filters postings down to Product Management/Design internships, and generates two saved plots: `experience_levels.png` and `company_sizes.png`.
- **data_processing.py** — Shared module with a `load_and_merge()` function that loads and merges the postings, companies, and employee datasets.
- **text_features.py** — Uses spaCy to search job posting descriptions for technical skills, soft skills, and qualifications, and counts how often each appears. Answers research questions 1 and 2.
- **ml_classifier.py** — Trains a Logistic Regression model, comparing several values of the `C` hyperparameter, to predict whether a posting belongs to a startup or a large company. Answers research question 3.
- **test_eda.py** — Tests for `eda.py`.
- **test_part3.py** — Tests for `text_features.py` and `ml_classifier.py`.

## Instructions to run

1. Install libraries and download datasets.
2. Run `python text_features.py`
3. Run `python ml_classifier.py`
4. Run test `python test_part3.py`

## Additional information

- `postings.csv` and `companies_sorted.csv` are both very large datasets ad may take a couple minutes to load.
