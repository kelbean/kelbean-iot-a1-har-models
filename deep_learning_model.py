"""
Human Activity Recognition (HAR) - Deep Learning Model
Securing the Internet of Things
By: Group 6
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3" # This is to hide TensorFlow's startup messages
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0" # Turn off oneDNN (removes warning message)

import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import keras
from keras import layers
import har_data

RANDOM_STATE = 42 # Makes the results (mostly) repeatable

INPUT_MODE = "magnitude" # Feeds the networks the overall movement strength

EPOCHS = 30 # For how many times a network sees the whole training set
BATCH_SIZE = 32 # For how many windows it looks at before adjusting itself

def prepare_inputs(windows): # Turns windows of shape (n, 100, 3) into what the networks read
    if INPUT_MODE == "magnitude":
        windows = np.sqrt((windows ** 2).sum(axis=2))[..., np.newaxis] # (n, 100, 1)
    return windows.astype("float32")

def build_cnn(n_channels, n_classes): # CNN model: convolution layers slide over the signal and learn short patterns
    return keras.Sequential([
        layers.Input(shape=(har_data.WINDOW_SIZE, n_channels)),
        layers.Conv1D(32, kernel_size=5, activation="relu"), # Learns short patterns
        layers.MaxPooling1D(pool_size=2), # Shrinks the signal
        layers.Conv1D(64, kernel_size=5, activation="relu"), # Learns bigger patterns
        layers.GlobalAveragePooling1D(), # Averages over the window
        layers.Dropout(0.3), # Reduces overfitting
        layers.Dense(32, activation="relu"),
        layers.Dense(n_classes, activation="softmax"), # One probability per activity
    ])

def build_lstm(n_channels, n_classes): # LSTM (RNN model): reads the window one reading at a time and remembers what it has seen so far
    return keras.Sequential([
        layers.Input(shape=(har_data.WINDOW_SIZE, n_channels)),
        layers.LSTM(32), # Reads the sequence in order
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dense(n_classes, activation="softmax"),
    ])

def predict_labels(model, encoder, X): # Predicted activity names for a set of windows
    probabilities = model.predict(X)
    return encoder.inverse_transform(np.argmax(probabilities, axis=1))

def show_matrix(title, y_true, y_pred, labels): # Accuracy with labelled confusion matrix (rows = true, columns = predicted)
    print(f"\n{title}: accuracy {accuracy_score(y_true, y_pred):.1%}")
    print(pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels),
                       index=[f"true {label}" for label in labels],
                       columns=[f"pred {label}" for label in labels]))

def main():
    # Data is loaded here and cut into raw windows (same functions as the random forest)
    public = har_data.load_public()
    train, test = har_data.split_by_subject(public, n_train=10)
    own = har_data.load_private()

    train_windows, y_train_text, _ = har_data.make_windows(train)
    test_windows, y_test_text, _ = har_data.make_windows(test)
    own_windows, y_own_text, _ = har_data.make_windows(own)

    X_train = prepare_inputs(train_windows)
    X_test = prepare_inputs(test_windows)
    X_own = prepare_inputs(own_windows)

    # Values are scaled using the TRAINING data's average and spread only
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True) + 1e-8
    X_train, X_test, X_own = [((X - mean) / std).astype("float32")
                              for X in (X_train, X_test, X_own)]

    # Networks need numbers, not names: so sitting/standing/walking is labeled by 0/1/2
    encoder = LabelEncoder().fit(y_train_text)
    y_train = encoder.transform(y_train_text)
    labels = [str(name) for name in encoder.classes_]

    print("HAR DEEP LEARNING - SUMMARY")
    print(f"Input      : {INPUT_MODE}, {har_data.WINDOW_SIZE} rows per window")
    print(f"Trained on : {train['subject'].nunique()} public subjects ({len(X_train)} windows), {EPOCHS} epochs")
    print(f"Test 1     : {test['subject'].nunique()} unseen public subjects ({len(X_test)} windows)")
    print(f"Test 2     : our recordings, {own['subject'].nunique()} people ({len(X_own)} windows)")

    # Each network is trained and tested
    results = []
    for name, build in (("1D CNN", build_cnn), ("LSTM", build_lstm)):
        keras.utils.set_random_seed(RANDOM_STATE)
        model = build(X_train.shape[2], len(labels))
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                      metrics=["accuracy"])

        start = time.perf_counter()
        history = model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE)
        seconds = time.perf_counter() - start

        pred_test = predict_labels(model, encoder, X_test)
        pred_own = predict_labels(model, encoder, X_own)

        print("\n" + "=" * 60)
        print(f"{name} (training accuracy at the last epoch: {history.history['accuracy'][-1]:.1%})")
        print("=" * 60)
        show_matrix("Test 1: unseen public subjects", y_test_text, pred_test, labels)
        show_matrix("Test 2: our own recordings", y_own_text, pred_own, labels)

        results.append({
            "model": name,
            "training time (s)": round(seconds),
            "Test 1 (public)": f"{accuracy_score(y_test_text, pred_test):.1%}",
            "Test 2 (ours)": f"{accuracy_score(y_own_text, pred_own):.1%}",
        })

    # Side by side comparison
    print("\nDEEP LEARNING COMPARISON")
    print(pd.DataFrame(results).to_string(index=False))

if __name__ == "__main__":
    main()