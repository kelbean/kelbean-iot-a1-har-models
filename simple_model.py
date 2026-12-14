"""
Human Activity Recognition (HAR) - Random Forest Model
Securing the Internet of Things
By: Group 6
"""

# IMPORTING MODULES

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import har_data # The data loader

RANDOM_STATE = 42 # Makes the results repeatable

def show_results(title, y_true, y_pred, labels): # Print accuracy, confusion matrix and per-activity precision/recall
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60 + "\n")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.1%}\n")

    matrix = pd.DataFrame( # Confusion matrix: each row is the TRUE activity, each column what the model predicted
        confusion_matrix(y_true, y_pred, labels=labels), 
        index=[f"true {label}" for label in labels],
        columns=[f"pred {label}" for label in labels],
    )
    print(matrix, "\n")
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0))

def main():
    # Public dataset is loaded and cleaned here; data is also split by subject
    public = har_data.load_public()
    train, test = har_data.split_by_subject(public, n_train=10)

    # Cut data into windows and features are computed
    train_windows, y_train, _ = har_data.make_windows(train)
    test_windows, y_test, _ = har_data.make_windows(test)
    X_train = har_data.window_features(train_windows)
    X_test = har_data.window_features(test_windows)

    # Random forest model is trained (many decision trees that vote on the activity)
    model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    labels = [str(label) for label in model.classes_]

    # Our own recordings are loaded here and turned into windows
    own = har_data.load_private()
    own_windows, y_own, own_subjects = har_data.make_windows(own)
    own_pred = model.predict(har_data.window_features(own_windows))

    # Results display
    print("\nHAR RANDOM FOREST - SUMMARY")
    print(f"Trained on: {train['subject'].nunique()} public subjects ({len(X_train)} windows)")
    print(f"Test 1: {test['subject'].nunique()} unseen public subjects ({len(X_test)} windows)")
    print(f"Test 2: Our recordings, {own['subject'].nunique()} people ({len(own_windows)} windows)")

    show_results("TEST 1: UNSEEN PUBLIC SUBJECTS", y_test, model.predict(X_test), labels)
    show_results("TEST 2: OUR OWN RECORDINGS", y_own, own_pred, labels)

    print("Accuracy per person (our recordings):")
    per_person = pd.Series(own_pred == y_own).groupby(own_subjects).mean()
    print(per_person.map("{:.0%}".format).to_string())

    print("\nFeatures the model relied on most:")
    importance = pd.Series(model.feature_importances_, index=X_train.columns)
    print(importance.sort_values(ascending=False).round(2).to_string())

if __name__ == "__main__":
    main()