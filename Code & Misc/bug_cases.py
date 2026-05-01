"""Intentional bug cases for the AI-100 final project."""

from __future__ import annotations

import numpy as np

from fixed_model import generate_synthetic_data


def _require_training_dependencies():
    try:
        import tensorflow as tf
        from sklearn.metrics import accuracy_score
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        missing = exc.name or "a required package"
        raise RuntimeError(
            f"Missing dependency: {missing}. Run `pip install -r requirements.txt`."
        ) from exc

    return tf, accuracy_score, train_test_split, StandardScaler


def _build_model(
    tf,
    output_activation: str = "sigmoid",
    learning_rate: float = 0.001,
    loss: str = "binary_crossentropy",
):
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(4,)),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(8, activation="relu"),
            tf.keras.layers.Dense(1, activation=output_activation),
        ]
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])
    return model


def _train_with_split(
    *,
    seed: int = 42,
    scale_train: bool = True,
    fit_scaler_on_test: bool = False,
    output_activation: str = "sigmoid",
    loss: str = "binary_crossentropy",
    learning_rate: float = 0.001,
    use_early_stopping: bool = True,
    random_labels: bool = False,
    imbalance: bool = False,
):
    tf, accuracy_score, train_test_split, StandardScaler = _require_training_dependencies()
    tf.random.set_seed(seed)

    dataset = generate_synthetic_data(seed=seed, imbalance=imbalance)
    X, y = dataset.X, dataset.y
    if random_labels:
        rng = np.random.default_rng(seed)
        y = rng.integers(0, 2, size=len(y))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    if scale_train:
        scaler = StandardScaler()
        if fit_scaler_on_test:
            # Bug: this leaks test information into preprocessing.
            X_test = scaler.fit_transform(X_test)
            X_train = scaler.transform(X_train)
        else:
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

    model = _build_model(
        tf,
        output_activation=output_activation,
        learning_rate=learning_rate,
        loss=loss,
    )

    callbacks = []
    if use_early_stopping:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True
            )
        )

    history = model.fit(
        X_train,
        y_train,
        validation_split=0.2,
        epochs=40,
        batch_size=32,
        verbose=0,
        callbacks=callbacks,
    )
    raw_predictions = model.predict(X_test, verbose=0).ravel()
    predictions = (raw_predictions >= 0.5).astype(int)
    accuracy = accuracy_score(y_test, predictions)
    return accuracy, history, raw_predictions


def bug_case_1_missing_feature_scaling():
    """Bug: the model trains directly on features with very different scales."""
    accuracy, _, _ = _train_with_split(scale_train=False)
    print(f"Bug case 1 - missing scaling accuracy: {accuracy:.3f}")


def bug_case_2_wrong_output_activation():
    """Bug: ReLU is incorrect for a binary probability output layer."""
    accuracy, _, raw_predictions = _train_with_split(output_activation="relu")
    print(
        "Bug case 2 - wrong activation accuracy: "
        f"{accuracy:.3f}, max raw prediction: {raw_predictions.max():.3f}"
    )


def bug_case_3_data_leakage():
    """Bug: the scaler is fit on the test set instead of the training set."""
    accuracy, _, _ = _train_with_split(fit_scaler_on_test=True)
    print(f"Bug case 3 - leaked preprocessing accuracy: {accuracy:.3f}")


def bug_case_4_wrong_loss_function():
    """Bug: mean squared error is a weak fit for binary classification."""
    accuracy, _, _ = _train_with_split(loss="mean_squared_error")
    print(f"Bug case 4 - wrong loss accuracy: {accuracy:.3f}")


def bug_case_5_no_train_test_split():
    """Bug: evaluation reuses training data, so the accuracy is misleading."""
    tf, accuracy_score, _, StandardScaler = _require_training_dependencies()
    tf.random.set_seed(42)
    dataset = generate_synthetic_data(seed=42)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(dataset.X)
    model = _build_model(tf)
    model.fit(X_scaled, dataset.y, epochs=25, batch_size=32, verbose=0)
    predictions = (model.predict(X_scaled, verbose=0).ravel() >= 0.5).astype(int)
    accuracy = accuracy_score(dataset.y, predictions)
    print(f"Bug case 5 - no split training-set accuracy: {accuracy:.3f}")


def bug_case_6_random_labels():
    """Bug: labels are random, so the network cannot learn a real pattern."""
    accuracy, _, _ = _train_with_split(random_labels=True)
    print(f"Bug case 6 - random labels accuracy: {accuracy:.3f}")


def bug_case_7_extremely_high_learning_rate():
    """Bug: the optimizer steps are too large for stable training."""
    accuracy, history, _ = _train_with_split(learning_rate=0.5)
    final_val_loss = history.history["val_loss"][-1]
    print(
        "Bug case 7 - high learning rate accuracy: "
        f"{accuracy:.3f}, final val_loss: {final_val_loss:.3f}"
    )


def bug_case_8_no_early_stopping():
    """Bug: training runs without early stopping, increasing overfit risk."""
    accuracy, history, _ = _train_with_split(use_early_stopping=False)
    print(
        "Bug case 8 - no early stopping accuracy: "
        f"{accuracy:.3f}, epochs trained: {len(history.history['loss'])}"
    )


def bug_case_9_extreme_class_imbalance():
    """Bug: the training data is heavily imbalanced, so accuracy can mislead."""
    accuracy, _, _ = _train_with_split(imbalance=True)
    print(f"Bug case 9 - class imbalance accuracy: {accuracy:.3f}")


def bug_case_10_wrong_feature_order():
    """Bug: prediction uses the wrong feature order, corrupting inputs."""
    (
        tf,
        accuracy_score,
        train_test_split,
        StandardScaler,
    ) = _require_training_dependencies()
    tf.random.set_seed(42)

    dataset = generate_synthetic_data(seed=42)
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.X, dataset.y, test_size=0.2, random_state=42, stratify=dataset.y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = _build_model(tf)
    model.fit(X_train_scaled, y_train, epochs=25, batch_size=32, verbose=0)

    wrong_order_test = X_test[:, [3, 2, 1, 0]]
    wrong_order_scaled = scaler.transform(wrong_order_test)
    predictions = (model.predict(wrong_order_scaled, verbose=0).ravel() >= 0.5).astype(int)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Bug case 10 - wrong feature order accuracy: {accuracy:.3f}")


BUG_CASES = {
    1: bug_case_1_missing_feature_scaling,
    2: bug_case_2_wrong_output_activation,
    3: bug_case_3_data_leakage,
    4: bug_case_4_wrong_loss_function,
    5: bug_case_5_no_train_test_split,
    6: bug_case_6_random_labels,
    7: bug_case_7_extremely_high_learning_rate,
    8: bug_case_8_no_early_stopping,
    9: bug_case_9_extreme_class_imbalance,
    10: bug_case_10_wrong_feature_order,
}
