import json
import pprint
import lms_solvers as ls
import time
from voting_elm import VotingELM
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
import activation_functions as af
import iris
import mnist
import monk1
import monk2
import monk3


# Experiment configuration
DATASETS = [iris, mnist, monk1, monk2, monk3]
SPLIT_SEED = 0
VALIDATION_SET_SIZE = 0.20
#SEEDS_FOR_MODEL_SELECTION = list(range(100, 110))  # 10 seeds
SEEDS_FOR_MODEL_SELECTION = [100]
SEEDS_FOR_FINAL_ASSESSMENT = list(range(1000, 1030))  # 30 seeds


HIDDEN_UNITS = [10, 25, 50, 100, 200]
ACTIVATIONS = [af.sigmoid, af.tanh, af.relu]
REGULARIZATIONS = [1e-5] #, 1e-3, 1e-1, 1.0]
ENSEMBLE_SIZES = [1, 3, 5, 7, 10, 15]  # k=1 is a standard ELM



def one_hot_to_label(Y):
    return np.argmax(Y, axis=1)

# get train, validation and test sets - but keep official tests if possible
def load_dataset_splits(dataset):
    if dataset is iris:
        X, Y = dataset.load()
        X_trainval, X_test, Y_trainval, Y_test = train_test_split(
            X, Y, test_size=0.20, random_state=SPLIT_SEED, stratify=one_hot_to_label(Y))
    else:
        X_trainval, Y_trainval, X_test, Y_test = dataset.load(official_split=True)

    X_train, X_val, Y_train, Y_val = train_test_split(
        X_trainval, Y_trainval, test_size=VALIDATION_SET_SIZE,
        random_state=SPLIT_SEED, stratify=one_hot_to_label(Y_trainval)  )
    
    return X_train, Y_train, X_val, Y_val, X_test, Y_test

def build_model(config, seed):
    return VotingELM(k=config["k"], hidden_units=config["hidden_units"],
                     activation=getattr(af, config["activation"]),
                     regularization=config["regularization"], solver=ls.np_linalg,
                     initial_seed=seed)

def evaluate(model, X_train, Y_train, X_val, Y_val):
    start = time.perf_counter()
    model.fit(X_train, Y_train)
    training_time = time.perf_counter() - start

    start = time.perf_counter()
    train_predictions = model.predict(X_train)
    train_predict_time = time.perf_counter() - start

    start = time.perf_counter()
    val_predictions = model.predict(X_val)
    val_predict_time = time.perf_counter() - start

    result  = {"train_accuracy": float(np.mean(train_predictions == one_hot_to_label(Y_train))),
               "val_accuracy": float(np.mean(val_predictions == one_hot_to_label(Y_val))),
               "training_time": training_time,
               "train_predict_time": train_predict_time,
               "val_predict_time": val_predict_time
               }
    return result

def get_configurations():
    configurations = []
    for hidden_units in HIDDEN_UNITS:
        for regularization in REGULARIZATIONS:
            for activation in ACTIVATIONS:
                for k in ENSEMBLE_SIZES:
                    configurations.append({"hidden_units": hidden_units,"regularization": regularization,
                        "activation": activation.__name__,"k": k})
    return configurations

# pick the best configuration after evaluating on validation set
def pick_best(results, dataset_name):
    configs = {}
    for result in results:
        if result["dataset"] != dataset_name:
            continue
        key = (result["hidden_units"], result["regularization"], result["activation"], result["k"])
        if key not in configs:
            configs[key] = []
        configs[key].append(result)

    if not configs:
        raise ValueError(f"no results for {dataset_name}")

    candidates = []
    for (hidden_units, regularization, activation, k), rows in configs.items():
        candidate = {
            "hidden_units": hidden_units,
            "regularization": regularization,
            "activation": activation,
            "k": k,
            "seeds_for_model_selection": len(rows),
            "mean_val_accuracy": float(np.mean([r["val_accuracy"] for r in rows])),
            "std_val_accuracy": float(np.std([r["val_accuracy"] for r in rows])),
            "mean_train_accuracy": float(np.mean([r["train_accuracy"] for r in rows])),
            "mean_training_time": float(np.mean([r["training_time"] for r in rows])),
            "mean_val_predict_time": float(np.mean([r["val_predict_time"] for r in rows])),
        }
        candidates.append(candidate)

    # pick best validation accuracy - if tie, pick the cheaper
    return max(candidates, key=lambda c: (c["mean_val_accuracy"],-c["hidden_units"] * c["k"], -c["k"]))







selection_results = []
final_results = []
best_params = {}

# 1 - select hyperparams using validation set
for dataset in DATASETS:
    name = dataset.__name__
    X_train, Y_train, X_val, Y_val, _, _ = load_dataset_splits(dataset)
    print(f"\n-------------model selection {name}")

    for config in get_configurations():
        for seed in SEEDS_FOR_MODEL_SELECTION:
            metrics = evaluate(build_model(config, seed), X_train, Y_train, X_val, Y_val)
            res = {"dataset": name, **config, "split_seed": SPLIT_SEED,"seed": seed, **metrics}
            selection_results.append(res)
            print(f"MS {str(res)}")

    best_params[name] = pick_best(selection_results, name)
    print(f"best config for {name}: {best_params[name]}")

# 2- fit again on train+valid sets with new seeds and predict on test set (final assessment)
for dataset in DATASETS:
    name = dataset.__name__
    X_train, Y_train, X_val, Y_val, X_test, Y_test = load_dataset_splits(dataset)
    X_trainval = np.concatenate((X_train, X_val), axis=0)
    Y_trainval = np.concatenate((Y_train, Y_val), axis=0)
    config = best_params[name]
    print(f"\n---------final test: {name}")

    for k in ENSEMBLE_SIZES:
        final_config = {**config, "k": k}
        for seed in SEEDS_FOR_FINAL_ASSESSMENT:
            model = build_model(final_config, seed)
            start = time.perf_counter()
            model.fit(X_trainval, Y_trainval)
            training_time = time.perf_counter() - start

            start = time.perf_counter()
            train_predictions = model.predict(X_trainval)
            train_predict_time = time.perf_counter() - start

            start = time.perf_counter()
            test_predictions = model.predict(X_test)
            test_predict_time = time.perf_counter() - start

            res = {
                "dataset": name, **{key: final_config[key] for key in ("hidden_units", "regularization", "activation", "k")},
                "split_seed": SPLIT_SEED, "seed": seed,
                "train_accuracy": float(np.mean(train_predictions == one_hot_to_label(Y_trainval))),
                "test_accuracy": float(np.mean(test_predictions == one_hot_to_label(Y_test))),
                "training_time": training_time,
                "train_predict_time": train_predict_time,
                "test_predict_time": test_predict_time,
            }
            final_results.append(res)
            print(f"FA {str(res)}")


# summary (mean) over the init seeds of the final results (fit on train+val and tested on test set)
summaries = {}
for name, config in best_params.items():
    summaries[name] = {
        "selected_params": {key: config[key] for key in ("hidden_units", "regularization", "activation")},
        "ensemble_sizes": {},
    }
    for k in ENSEMBLE_SIZES:
        res = [r for r in final_results if r["dataset"] == name and r["k"] == k]
        summaries[name]["ensemble_sizes"][str(k)] = {
            "mean_test_accuracy": float(np.mean([r["test_accuracy"] for r in res])),
            "std_test_accuracy": float(np.std([r["test_accuracy"] for r in res])),
            "mean_train_accuracy": float(np.mean([r["train_accuracy"] for r in res])),
            "mean_training_time": float(np.mean([r["training_time"] for r in res])),
            "mean_test_predict_time": float(np.mean([r["test_predict_time"] for r in res])),
            "seeds_for_final_assessment": len(res),
        }

def save_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")

def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")

RESULTS_DIR = Path(__file__).parent / "results"
save_jsonl(RESULTS_DIR / "model_selection.jsonl", selection_results)
save_jsonl(RESULTS_DIR / "final_evaluation.jsonl", final_results)
save_json(RESULTS_DIR / "best_params.json", best_params)
save_json(RESULTS_DIR / "final_evaluation_summary.json", summaries)
print(f"\nresults saved to {RESULTS_DIR.resolve()}")


