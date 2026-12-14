"""
Human Activity Recognition (HAR) - Data Loader
Securing the Internet of Things
By: Group 6
"""

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from secure_data import read_private_csv

# === SETTINGS ===

PUBLIC_DIR = "data/public"
PRIVATE_DIR = "data/private"

ACC_COLS = ["Acc-X", "Acc-Y", "Acc-Z"]            # linear acceleration (without gravity)
ACTIVITIES = ["sitting", "standing", "walking"]   # the activities we chose to do

WINDOW_SIZE = 100 # rows per window (one window = one training example)

PHYPHOX_COLUMNS = { # To match the columns from our Phyphox data with the public dataset
    "Time (s)": "time",
    "Linear Acceleration x (m/s^2)": "Acc-X",
    "Linear Acceleration y (m/s^2)": "Acc-Y",
    "Linear Acceleration z (m/s^2)": "Acc-Z",
}


# === CLEANING AND NORMALISING THE PUBLIC DATA ===

def load_public(): # Combines the separate csv data of the subjects into one clean table
    files = sorted(glob.glob(f"{PUBLIC_DIR}/*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {PUBLIC_DIR}")

    frames = []
    for subject_id, path in enumerate(files):
        df = pd.read_csv(path)
        df = df.rename(columns={"Axx-Y": "Acc-Y"}) # Spotted column name typo from the public data is fixed
        df["subject"] = subject_id # Each file is one person
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)

    data["activity"] = data["activity"].astype(str).str.strip().str.lower() # Activity label normalisation
    data = data[data["activity"].isin(ACTIVITIES)] # Only selects the activities we chose to do (to match public and private results)
    data = data[ACC_COLS + ["activity", "subject"]]

    # Note: 40% of rows repeat the previous reading (the logging rate was higher than the sensor rate). We keep them to preserve the timing.
    missing = int(data.isna().sum().sum())
    print("\nMissing values in public data:", missing)
    return data.dropna().reset_index(drop=True)

def split_by_subject(data, n_train=10): # Divides the public data for training and testing (by individual)
    train = data[data["subject"] < n_train] # Subjects ID 0-9 are used for training
    test = data[data["subject"] >= n_train] # Subjects ID 10 and 11 are used for testing
    return train, test


# === CLEANING AND NORMALISING THE PRIVATE DATA (OUR RECORDINGS FROM PHYPHOX) ===

def recording_name(path): # This is simply for later use to identify each csv file by their id, name, and activity
    name = Path(path).name
    for suffix in (".enc", ".csv"):
        name = name.removesuffix(suffix)
    return name

def load_private(): # Loads our OWN recordings from the Phyphox app
    files = {}
    for path in sorted(glob.glob(f"{PRIVATE_DIR}/*.csv")) + sorted(glob.glob(f"{PRIVATE_DIR}/*.csv.enc")):
        files[recording_name(path)] = path
    if not files:
        raise FileNotFoundError(f"No recordings found in {PRIVATE_DIR}")

    frames = []
    for name, path in files.items(): # Data labelling based on file name with error handling to match data
        parts = name.split("_")
        if len(parts) != 3:
            print("Skipping badly named file (expected person_activity_number):", path)
            continue
        person, activity, _ = parts
        activity = activity.lower()
        if activity not in ACTIVITIES:
            print("Skipping unknown activity:", path)
            continue

        df = read_private_csv(path).rename(columns=PHYPHOX_COLUMNS)

        df["activity"] = activity
        df["subject"] = person
        frames.append(df[ACC_COLS + ["activity", "subject"]])

    own = pd.concat(frames, ignore_index=True)
    print("Private rows per activity:\n", own["activity"].value_counts())
    return own

def compare_scale(public, own): # Sanity check to see if the data we recorded matches with the public data
    for name, data in (("Public", public), ("Own", own)):
        magnitude = np.sqrt((data[ACC_COLS] ** 2).sum(axis=1))
        print(f"\n{name} movement strength:")
        print(magnitude.groupby(data["activity"]).agg(["mean", "std"]).round(3))


# === WINDOWS AND FEATURES ===

def make_windows(data, window=WINDOW_SIZE): # To cut the recordings into chunks for better pattern reading
    windows, labels, subjects = [], [], []
    for (subject, activity), group in data.groupby(["subject", "activity"]):
        values = group[ACC_COLS].to_numpy()
        for start in range(0, len(values) - window + 1, window):
            windows.append(values[start:start + window])
            labels.append(activity)
            subjects.append(subject)
    return np.array(windows), np.array(labels), np.array(subjects)


def window_features(windows): # To summarise each chunks
    strength = np.sqrt((windows ** 2).sum(axis=2)) # Shape (n_windows, window)
    return pd.DataFrame({
        "mean": strength.mean(axis=1), # Average movement
        "std": strength.std(axis=1), # How much it varies (large when walking)
        "min": strength.min(axis=1),
        "max": strength.max(axis=1),
    })