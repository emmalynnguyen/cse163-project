"""
Emmalyn Nguyen
CSE 163
Part 3 - Final Report & Code

This file trains a logistic regression model to classify job postings
as either a startup or a large company based on features from the posting.
"""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from data_processing import load_and_merge
from text_features import count_keyword_matches, \
    TECHNICAL_SKILLS, SOFT_SKILLS, QUALIFICATIONS


def label_company_size(size):
    """
    Labels the company size as either "startup" or "large" based on the
    numberic company size where 0 = startup (size 1-3) and 1 = large
    (size 5-7).
    Returns None for size 4 since it is not a startup nor a large company.
    Returns None for missing values.
    """
    if pd.isna(size):
        return None
    if size <= 3:
        return 0
    elif size >= 5:
        return 1

    return None


def build_features(merged):
    """
    Builds the features and labels for the logistic regression model
    based on the merged postings and companies data frame. Features
    include the number of technical skills, soft skills,
    qualifications mentioned in the job posting description, and
    an experience level with 0 = startup and 1 = large company.
    Returns the features and labels.
    """
    data = merged.copy()
    data["label"] = data["company_size"].apply(label_company_size)
    data = data.dropna(subset=["label", "description_x"])

    skill_counts, _ = count_keyword_matches(
        data, "description_x", TECHNICAL_SKILLS + SOFT_SKILLS
    )
    qualification_counts, _ = count_keyword_matches(
        data, "description_x", QUALIFICATIONS
    )
    features = pd.DataFrame({
        "skill_count": skill_counts.values,
        "qualification_count": qualification_counts.values,
    }, index=data.index)
    experience_dummies = pd.get_dummies(
        data["formatted_experience_level"], prefix="exp"
    )
    features = pd.concat([features, experience_dummies], axis=1)
    labels = data["label"].astype(int)
    return features, labels


def train_and_evaluate(features, labels):
    """
    Splits the data into training and testing sets and trains a logistic
    regression model for each C value in the list.
    Prints the accuracy metrics to compare models and find the best model.
    Prints which features are most important for the best prediction.
    """
    features_train, features_test, labels_train, labels_test = \
        train_test_split(
            features, labels, test_size=0.3, random_state=42
        )

    best_c = None
    best_accuracy = -1
    best_model = None
    for c in [0.01, 0.1, 1, 10]:
        model = LogisticRegression(C=c, max_iter=1000)
        model.fit(features_train, labels_train)

        train_accuracy = accuracy_score(
            labels_train, model.predict(features_train)
        )
        test_accuracy = accuracy_score(
            labels_test, model.predict(features_test)
        )
        print(f"C={c}: Train Accuracy={train_accuracy:.3f}, "
              f"Test Accuracy={test_accuracy:.3f}")
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            best_c = c
            best_model = model

    print(f"Best C Value={best_c} " f"Test Accuracy={best_accuracy:.3f}")
    print("Feature importance:")
    print("Positive = pushes prediction towards 'large company'.")
    print("Negative = pushes prediction towards 'startup'.")
    for name, coef in zip(features.columns, best_model.coef_[0]):
        print(f"{name}: {coef:.3f}")


def main():
    merged = load_and_merge()
    features, labels = build_features(merged)
    train_and_evaluate(features, labels)


if __name__ == "__main__":
    main()
