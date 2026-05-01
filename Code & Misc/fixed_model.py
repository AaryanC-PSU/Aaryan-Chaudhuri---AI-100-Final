"""Clean reference model for the AI-100 final project.

This file is intentionally based on the student's midterm project:
- same gameplay prediction theme
- same core features
- same synthetic-data idea

The final project keeps that base but packages it into a debugging lab.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DatasetBundle:
    X: np.ndarray
    y: np.ndarray


def make_dataset(sample_count: int = 2500, seed: int = 7) -> pd.DataFrame:
    """Midterm-style synthetic dataset for boss-fight outcomes."""
    rng = np.random.default_rng(seed)

    player_level = rng.integers(1, 61, size=sample_count)
    weapon_upgrade = rng.integers(0, 11, size=sample_count)
    prior_attempts = rng.integers(0, 21, size=sample_count)
    reaction_time_ms = rng.integers(180, 501, size=sample_count)

    score = (
        0.08 * player_level
        + 0.35 * weapon_upgrade
        + 0.18 * prior_attempts
        - 0.012 * reaction_time_ms
        + rng.normal(0, 0.8, size=sample_count)
    )
    prob_win = 1 / (1 + np.exp(-score))
    prob_win = 0.65 * prob_win
    outcome = (rng.random(size=sample_count) < prob_win).astype(int)

    return pd.DataFrame(
        {
            "player_level": player_level,
            "weapon_upgrade": weapon_upgrade,
            "prior_attempts": prior_attempts,
            "reaction_time_ms": reaction_time_ms,
            "outcome": outcome,
        }
    )


def generate_synthetic_data(
    sample_count: int = 2500, seed: int = 7, imbalance: bool = False
) -> DatasetBundle:
    """Return arrays for the final project, derived from the midterm dataset."""
    df = make_dataset(sample_count=sample_count, seed=seed)
    y = df["outcome"].to_numpy().copy()

    if imbalance:
        rng = np.random.default_rng(seed + 99)
        positive_mask = y == 1
        keep_positive = rng.random(positive_mask.sum()) < 0.2
        y[positive_mask] = keep_positive.astype(int)

    X = df[
        ["player_level", "weapon_upgrade", "prior_attempts", "reaction_time_ms"]
    ].to_numpy(dtype=float)
    return DatasetBundle(X=X, y=y)


def _require_training_dependencies():
    try:
        import tensorflow as tf
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            confusion_matrix,
        )
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        missing = exc.name or "a required package"
        raise RuntimeError(
            f"Missing dependency: {missing}. Run `pip install -r requirements.txt`."
        ) from exc

    return tf, accuracy_score, classification_report, confusion_matrix, train_test_split, StandardScaler


def run_fixed_model(seed: int = 7) -> dict[str, object]:
    """Train and evaluate the clean classification model."""
    (
        tf,
        accuracy_score,
        classification_report,
        confusion_matrix,
        train_test_split,
        StandardScaler,
    ) = _require_training_dependencies()

    tf.keras.utils.set_random_seed(1)
    dataset = generate_synthetic_data(seed=seed)

    X_train, X_test, y_train, y_test = train_test_split(
        dataset.X,
        dataset.y,
        test_size=0.2,
        random_state=seed,
        stratify=dataset.y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(4,)),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(8, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train_scaled,
        y_train,
        validation_split=0.2,
        epochs=50,
        batch_size=32,
        verbose=0,
        callbacks=[early_stopping],
    )

    probabilities = model.predict(X_test_scaled, verbose=0).ravel()
    predictions = (probabilities >= 0.5).astype(int)

    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions)
    report = classification_report(y_test, predictions, digits=3)

    result = {
        "accuracy": accuracy,
        "confusion_matrix": matrix,
        "classification_report": report,
        "epochs_ran": len(history.history["loss"]),
    }

    print("\nFixed model results")
    print(f"Accuracy: {accuracy:.3f}")
    print(f"Epochs trained: {result['epochs_ran']}")
    print("Confusion matrix:")
    print(matrix)
    print("Classification report:")
    print(report)

    return result
