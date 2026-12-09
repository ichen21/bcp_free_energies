import os
import gc
import json
import argparse
import numpy as np
import tensorflow as tf

# ============================
# Config
# ============================
DATA_DIR = "datasets/model_training"
DENSITIES = ["dens3", "dens5"]

# Strict 3-way architecture-disjoint split (no simulation or chain architecture shared across splits)
TRAIN_CHAINS = [
    "A5B5", "A7B3",                          # N = 10
    "A7B6", "A10B3",                         # N = 13
    "A7B8", "A13B2",                         # N = 15
    "A9B8", "A13B4",                         # N = 17
    "A10B10", "A13B7", "A15B5", "A17B3",     # N = 20
]
VAL_CHAINS = [
    "A6B6", "A9B3",                          # N = 12
    "A8B8", "A10B6",                         # N = 16
]
TEST_CHAINS = [
    "A7B7", "A9B5",                          # N = 14
    "A9B9", "A14B4",                         # N = 18
]

MODEL_CONFIGS = {
    "i": {
        "project_name": "alpha_dF_model_disjoint_hpo",
        "features": ["alpha"],
    },
    "ii": {
        "project_name": "alpha_AB_H_K_dF_model_disjoint_hpo",
        "features": ["meanEAB", "meanEH", "meanEK", "alpha"],
    },
    "iii": {
        "project_name": "alpha_AB_H_K_std_dF_model_disjoint_hpo",
        "features": ["meanEAB", "stdEAB", "meanEH", "stdEH", "meanEK", "stdEK", "alpha"],
    },
    "iv": {
        "project_name": "alpha_AB_H_K_std_cov_dF_model_disjoint_hpo",
        "features": [
            "meanEAB", "stdEAB", "covEAB",
            "meanEH",  "stdEH",  "covEH",
            "meanEK",  "stdEK",  "covEK",
            "alpha",
        ],
    },
}

TARGET_NAME = "dF"
Np = 20


# ============================
# Data pipeline
# ============================
def count_lines(path):
    with open(path) as f:
        return sum(1 for _ in f)


def build_split_file_lists(chains, feature_names, densities=DENSITIES):
    """Build per-feature and target CSV file lists across chains x densities."""
    feature_csv_groups = [[] for _ in feature_names]
    target_csvs = []
    total_rows = 0

    for dens in densities:
        for chain in chains:
            t_path = os.path.join(DATA_DIR, dens, f"{chain}_{TARGET_NAME}.csv")
            if not os.path.isfile(t_path):
                raise FileNotFoundError(f"Missing target file: {t_path}")
            target_csvs.append(t_path)
            total_rows += count_lines(t_path)
            for idx, feat in enumerate(feature_names):
                f_path = os.path.join(DATA_DIR, dens, f"{chain}_{feat}.csv")
                if not os.path.isfile(f_path):
                    raise FileNotFoundError(f"Missing feature file: {f_path}")
                feature_csv_groups[idx].append(f_path)

    return feature_csv_groups, target_csvs, total_rows


def create_disjoint_datasets(feature_names, Np=20):
    def parse_line(*lines):
        *feature_lines, target_line = lines
        rows = []
        for line in feature_lines:
            row = tf.strings.to_number(tf.strings.split(line, ","), tf.float32)
            n = tf.shape(row)[0]
            rows.append(
                tf.cond(
                    n < 2,                                     # scalar (alpha)
                    lambda: row,
                    lambda: tf.pad(row, [[0, Np - n]], constant_values=-1),
                )
            )
        features = tf.concat(rows, axis=0)
        target   = tf.strings.to_number(tf.strings.split(target_line, ","), tf.float32)
        return features, target

    def make_ds_from_groups(feature_csv_groups, target_csvs):
        full = tf.data.Dataset.from_tensor_slices((*feature_csv_groups, target_csvs))

        def make_one_chain_ds(*csv_group):
            feature_csvs, target_csv = list(csv_group[:-1]), csv_group[-1]
            datasets = [tf.data.TextLineDataset(f) for f in feature_csvs] + [
                tf.data.TextLineDataset(target_csv)
            ]
            return tf.data.Dataset.zip(tuple(datasets)).map(
                parse_line, num_parallel_calls=tf.data.AUTOTUNE
            )

        return full.interleave(
            lambda *csv_group: make_one_chain_ds(*csv_group),
            cycle_length=len(target_csvs),
            block_length=1,
            num_parallel_calls=tf.data.AUTOTUNE,
            deterministic=True,
        )

    train_feats, train_tgts, train_n = build_split_file_lists(TRAIN_CHAINS, feature_names)
    val_feats,   val_tgts,   val_n   = build_split_file_lists(VAL_CHAINS, feature_names)
    test_feats,  test_tgts,  test_n  = build_split_file_lists(TEST_CHAINS, feature_names)

    train_ds = (
        make_ds_from_groups(train_feats, train_tgts)
        .shuffle(train_n, reshuffle_each_iteration=True)
        .cache()
    )
    val_ds  = make_ds_from_groups(val_feats, val_tgts).cache()
    test_ds = make_ds_from_groups(test_feats, test_tgts)

    return train_ds, val_ds, test_ds, train_n, val_n, test_n


# ============================
# Model
# ============================
def make_loss(name):
    return {
        "mse":       tf.keras.losses.MeanSquaredError(),
        "mae":       tf.keras.losses.MeanAbsoluteError(),
        "huber_1":   tf.keras.losses.Huber(delta=1.0),
        "huber_0_5": tf.keras.losses.Huber(delta=0.5),
    }[name.lower()]


def build_model_from_hp(hp, num_features):
    num_layers  = hp.Int("num_layers", 4, 12)
    nodes       = hp.Int("nodes_per_layer", 64, 1024, step=32)
    activation  = hp.Choice("activation", ["relu", "leaky_relu"])
    leaky_alpha = hp.Choice("leaky_alpha", [0.01, 0.1, 0.2, 0.3])
    lr          = hp.Choice("lr", [0.1, 0.01, 0.001, 0.0001])
    loss_name   = hp.Choice("loss", ["mse", "mae", "huber_1", "huber_0_5"])

    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Input(shape=(num_features,)))
    for _ in range(num_layers):
        model.add(tf.keras.layers.Dense(nodes))
        if activation == "relu":
            model.add(tf.keras.layers.ReLU())
        else:
            model.add(tf.keras.layers.LeakyReLU(alpha=leaky_alpha))
    model.add(tf.keras.layers.Dense(1, activation="linear"))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=make_loss(loss_name),
        metrics=[
            tf.keras.metrics.MeanSquaredError(name="mse"),
            tf.keras.metrics.MeanAbsoluteError(name="mae"),
        ],
    )
    return model


# ============================
# Prediction helpers
# ============================
def extract_predictions_and_targets(model, dataset, batch_size=2048):
    batched = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    targets = np.concatenate([y.numpy() for _, y in batched], axis=0).squeeze()
    preds   = model.predict(batched, verbose=0).squeeze()
    return preds, targets


def compute_r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / ss_tot)


def save_parity_data(preds, targets, out_dir, prefix):
    np.save(os.path.join(out_dir, f"{prefix}_predictions.npy"), preds)
    np.save(os.path.join(out_dir, f"{prefix}_targets.npy"), targets)
    csv_path = os.path.join(out_dir, f"{prefix}_parity.csv")
    with open(csv_path, "w") as f:
        f.write("true,predicted\n")
        for t, p in zip(targets, preds):
            f.write(f"{t},{p}\n")
    print(f"  Saved {prefix} parity data ({len(targets)} points) -> {csv_path}")


def run_hpo_for_model(model_key):
    import keras_tuner as kt

    cfg = MODEL_CONFIGS[model_key]
    feature_names = cfg["features"]
    project_name  = cfg["project_name"]

    eval_batch_size      = 2048
    epochs               = 40
    patience             = 10
    max_trials           = 40
    executions_per_trial = 1
    tuner_dir            = "models"

    print(f"\n{'='*70}")
    print(f"RUNNING HPO FOR MODEL ({model_key}): {project_name}")
    print(f"  Features: {feature_names}")
    print(f"{'='*70}")

    train_ds_raw, val_ds_raw, test_ds_raw, train_n, val_n, test_n = create_disjoint_datasets(
        feature_names=feature_names, Np=Np
    )

    val_ds_eval  = val_ds_raw.batch(eval_batch_size).prefetch(tf.data.AUTOTUNE)
    test_ds_eval = test_ds_raw.batch(eval_batch_size).prefetch(tf.data.AUTOTUNE)

    n_vec = sum(1 for f in feature_names if f != "alpha")
    n_sca = sum(1 for f in feature_names if f == "alpha")
    num_features = n_vec * Np + n_sca
    val_steps = max(1, int(np.ceil(val_n / eval_batch_size)))

    print(f"train_n = {train_n}, val_n = {val_n}, test_n = {test_n}")
    print(f"num_features = {num_features}, val_steps = {val_steps}")

    class BatchSizeTuner(kt.RandomSearch):
        def run_trial(self, trial, *args, **kwargs):
            hp = trial.hyperparameters
            batch_size = hp.Choice("batch_size", values=[32, 64, 128, 256, 512])
            train_batched = train_ds_raw.batch(batch_size).prefetch(tf.data.AUTOTUNE)
            kwargs["x"]                = train_batched
            kwargs["validation_data"]  = val_ds_eval
            kwargs["steps_per_epoch"]  = int(np.round(train_n / batch_size))
            kwargs["validation_steps"] = val_steps
            return super().run_trial(trial, *args, **kwargs)

    tuner = BatchSizeTuner(
        hypermodel=lambda hp: build_model_from_hp(hp, num_features=num_features),
        objective=kt.Objective("val_mse", direction="min"),
        max_trials=max_trials,
        executions_per_trial=executions_per_trial,
        directory=tuner_dir,
        project_name=project_name,
        overwrite=False,
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=patience, restore_best_weights=True
    )

    tuner.search(epochs=epochs, callbacks=[early_stopping], verbose=1)

    best_hp    = tuner.get_best_hyperparameters(num_trials=1)[0]
    best_model = tuner.get_best_models(num_models=1)[0]

    print(f"\nBEST HP for model ({model_key}):")
    print(best_hp.values)

    test_metrics = best_model.evaluate(test_ds_eval, verbose=0)
    test_report  = dict(zip(best_model.metrics_names, [float(x) for x in test_metrics]))

    out_dir = os.path.join(tuner_dir, project_name, "best_export")
    os.makedirs(out_dir, exist_ok=True)

    best_model_path = os.path.join(out_dir, "best_model.keras")
    best_model.save(best_model_path)
    with open(os.path.join(out_dir, "best_hparams.json"), "w") as f:
        json.dump(best_hp.values, f, indent=2)
    with open(os.path.join(out_dir, "test_report.json"), "w") as f:
        json.dump(test_report, f, indent=2)

    parity_dir = os.path.join(out_dir, "parity_data")
    os.makedirs(parity_dir, exist_ok=True)

    train_preds, train_targets = extract_predictions_and_targets(best_model, train_ds_raw, batch_size=eval_batch_size)
    save_parity_data(train_preds, train_targets, parity_dir, prefix="train")

    val_preds, val_targets = extract_predictions_and_targets(best_model, val_ds_raw, batch_size=eval_batch_size)
    save_parity_data(val_preds, val_targets, parity_dir, prefix="val")

    test_preds, test_targets = extract_predictions_and_targets(best_model, test_ds_raw, batch_size=eval_batch_size)
    save_parity_data(test_preds, test_targets, parity_dir, prefix="test")

    summary = {
        "model_key": model_key,
        "features": feature_names,
        "train_n_samples": int(len(train_targets)),
        "train_mse": float(np.mean((train_preds - train_targets) ** 2)),
        "train_mae": float(np.mean(np.abs(train_preds - train_targets))),
        "train_r2": compute_r2(train_targets, train_preds),
        "val_n_samples": int(len(val_targets)),
        "val_mse": float(np.mean((val_preds - val_targets) ** 2)),
        "val_mae": float(np.mean(np.abs(val_preds - val_targets))),
        "val_r2": compute_r2(val_targets, val_preds),
        "test_n_samples": int(len(test_targets)),
        "test_mse": float(np.mean((test_preds - test_targets) ** 2)),
        "test_mae": float(np.mean(np.abs(test_preds - test_targets))),
        "test_r2": compute_r2(test_targets, test_preds),
    }
    with open(os.path.join(parity_dir, "parity_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    results = []
    for t in tuner.oracle.get_best_trials(num_trials=max_trials):
        row = {"trial_id": t.trial_id, "score_val_loss": float(t.score)}
        row.update(t.hyperparameters.values)
        results.append(row)
    results.sort(key=lambda r: r["score_val_loss"])

    csv_path = os.path.join(out_dir, "trials_sorted.csv")
    if results:
        keys = list(results[0].keys())
        with open(csv_path, "w") as f:
            f.write(",".join(keys) + "\n")
            for r in results:
                f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")

    print(f"\nSaved best model to: {best_model_path}")
    print(f"Saved trials to: {csv_path}")

    tf.keras.backend.clear_session()
    gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run KerasTuner HPO on strict 3-way disjoint split.")
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["i", "ii", "iii", "iv", "all"],
        help="Which model (i, ii, iii, iv) or 'all' to run sequentially.",
    )
    args = parser.parse_args()

    keys = ["i", "ii", "iii", "iv"] if args.model == "all" else [args.model]
    for key in keys:
        run_hpo_for_model(key)
