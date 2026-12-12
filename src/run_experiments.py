import argparse
import json
import time
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import numpy as np
import lms_solvers as ls
import activation_functions as af
from voting_elm import VotingELM
from sklearn.model_selection import train_test_split, GroupShuffleSplit

import iris
import mnist
import monk1
import monk2
import monk3
import monk1_1hot
import monk2_1hot
import monk3_1hot
import uci_har
import cifar10
import adult

DATASET_MODULES = {
    "iris": iris,
    "mnist": mnist,
    "monk1": monk1,
    "monk2": monk2,
    "monk3": monk3,
    "monk1_1hot": monk1_1hot,
    "monk2_1hot": monk2_1hot,
    "monk3_1hot": monk3_1hot,
    "uci_har": uci_har,
    "cifar10": cifar10,
    "adult": adult,
}

DEFAULT_DATASETS = list(DATASET_MODULES.keys())
DATASETS = [iris] # will be replaced by a complete list when program reads the args

# Experiment configuration
SPLIT_SEED = 0
VALIDATION_SET_SIZE = 0.20

# The number of jobs can be changed from the command line with --num-jobs.
MODEL_SELECTION_SEED_START = 100
NUMBER_OF_MODEL_SELECTION_SEEDS = 10
FINAL_ASSESSMENT_SEED_START = 1000
NUMBER_OF_FINAL_SEEDS = 25

HIDDEN_UNITS = [8, 16, 32, 64, 128, 256]
ENSEMBLE_SIZES = [1, 2, 4, 8, 16, 32]

# params to be selected by model selection phase (hold-out validation)
MODEL_SELECTION_HIDDEN_UNITS = HIDDEN_UNITS
ACTIVATIONS = [af.sigmoid, af.tanh, af.relu]
REGULARIZATIONS = [1e-5, 1e-3, 1e-1, 1.0]

# params for final experiments (will vary these)
ENSEMBLE_SIZES_FOR_ACCURACY = ENSEMBLE_SIZES
ENSEMBLE_SIZES_FOR_CAPACITY_SWEEP = ENSEMBLE_SIZES
HIDDEN_UNITS_FOR_CAPACITY_SWEEP = HIDDEN_UNITS

# configs with same number of hidden units (ensamble_size * hidden_units)
FIXED_CAPACITY_CONFIGURATIONS = [
    (1, 256),
    (2, 128),
    (4, 64),
    (8, 32),
    (16, 16),
    (32, 8),
]


RESULTS_DIR = Path(__file__).parent / "results"


def one_hot_to_label(Y):
    return np.argmax(Y, axis=1)


def load_dataset_splits(dataset):
    if dataset.__name__ == "iris":
        X, Y = dataset.load()
        X_trainval, X_test, Y_trainval, Y_test = train_test_split(
            X, Y, test_size=0.20, random_state=SPLIT_SEED,
            stratify=one_hot_to_label(Y)
        )
    else:
        X_trainval, Y_trainval, X_test, Y_test = dataset.load(official_split=True)

    # uci_har windows overlap and come from the same volunteers: a random split would
    # put windows of the same person in train and validation (optimistic validation).
    # so we split by subject, like the official train/test partition does.
    if dataset.__name__ == "uci_har":
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=VALIDATION_SET_SIZE, random_state=SPLIT_SEED
        )
        train_idx, val_idx = next(
            splitter.split(X_trainval, groups=dataset.load_train_subjects())
        )
        return (X_trainval[train_idx], Y_trainval[train_idx],
                X_trainval[val_idx], Y_trainval[val_idx], X_test, Y_test)

    X_train, X_val, Y_train, Y_val = train_test_split(
        X_trainval, Y_trainval, test_size=VALIDATION_SET_SIZE,
        random_state=SPLIT_SEED, stratify=one_hot_to_label(Y_trainval)
    )
    return X_train, Y_train, X_val, Y_val, X_test, Y_test

# standardization (for iris and adult)
def preprocess_data(dataset, X_train, X_val=None, X_test=None):
    if dataset.__name__ == "iris":
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)

        if X_val is not None:
            X_val = scaler.transform(X_val)

        if X_test is not None:
            X_test = scaler.transform(X_test)

    elif dataset.__name__ == "adult":
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            )),
        ])
        preprocessor = ColumnTransformer([
            ("numeric", numeric_pipeline, list(range(6))),
            ("categorical", categorical_pipeline, list(range(6, 14))),
        ])
        X_train = preprocessor.fit_transform(X_train)
        if X_val is not None:
            X_val = preprocessor.transform(X_val)
        if X_test is not None:
            X_test = preprocessor.transform(X_test)
        X_train = X_train.astype(np.float64)
        if X_val is not None:
            X_val = X_val.astype(np.float64)
        if X_test is not None:
            X_test = X_test.astype(np.float64)

    return X_train, X_val, X_test

def build_model(config, seed):
    return VotingELM(
        k=config["k"],
        hidden_units=config["hidden_units"],
        activation=getattr(af, config["activation"]),
        regularization=config["regularization"],
        solver=ls.qr,
        initial_seed=seed,
    )


def evaluate_validation(config, seed, X_train, Y_train, X_val, Y_val):
    model = build_model(config, seed)
    start = time.perf_counter()
    model.fit(X_train, Y_train)
    train_fit_time = time.perf_counter() - start

    start = time.perf_counter()
    train_predictions = model.predict(X_train)
    train_predict_time = time.perf_counter() - start

    start = time.perf_counter()
    val_predictions = model.predict(X_val)
    val_predict_time = time.perf_counter() - start

    return {
        "train_accuracy": float(np.mean(train_predictions == one_hot_to_label(Y_train))),
        "val_accuracy": float(np.mean(val_predictions == one_hot_to_label(Y_val))),
        "train_fit_time": train_fit_time,
        "train_predict_time": train_predict_time,
        "val_predict_time": val_predict_time,
    }

# final fit on train+validation sets and evaluate on unseen test set
def evaluate_test(config, seed, X_trainval, Y_trainval, X_test, Y_test):
    model = build_model(config, seed)
    start = time.perf_counter()
    model.fit(X_trainval, Y_trainval)
    trainval_fit_time = time.perf_counter() - start

    start = time.perf_counter()
    trainval_predictions = model.predict(X_trainval)
    trainval_predict_time = time.perf_counter() - start

    start = time.perf_counter()
    test_predictions = model.predict(X_test)
    test_predict_time = time.perf_counter() - start

    return {
        "trainval_accuracy": float(np.mean(trainval_predictions == one_hot_to_label(Y_trainval))),
        "test_accuracy": float(np.mean(test_predictions == one_hot_to_label(Y_test))),
        "trainval_fit_time": trainval_fit_time,
        "trainval_predict_time": trainval_predict_time,
        "test_predict_time": test_predict_time,
    }


#model selection is done in stardard elm (i.e. k=1)
def get_model_selection_configurations():
    configurations = []
    for hidden_units in MODEL_SELECTION_HIDDEN_UNITS:
        for activation in ACTIVATIONS:
            for regularization in REGULARIZATIONS:
                configurations.append({
                    "hidden_units": hidden_units,
                    "activation": activation.__name__,
                    "regularization": regularization,
                    "k": 1,
                })
    return configurations

# reutrns the list of configuration we will experiment on to answer the project "questions"
# can contain duplicated configs
def get_experiment_groups(best_config):
    common = {
        "activation": best_config["activation"],
        "regularization": best_config["regularization"],
    }

    return {
        # vary K to answer: Does voting improve accuracy as the ensemble grows?
        "ensemble_size": [
            {
                **common,
                "hidden_units": best_config["hidden_units"],
                "k": k,
            }
            for k in ENSEMBLE_SIZES_FOR_ACCURACY
        ],

        # vary hidden and K to answer: Can smaller ensemble members match a larger single ELM at similar capacity?
        "model_capacity": [
            {
                **common,
                "hidden_units": hidden_units,
                "k": k,
            }
            for hidden_units in HIDDEN_UNITS_FOR_CAPACITY_SWEEP
            for k in ENSEMBLE_SIZES_FOR_CAPACITY_SWEEP
        ],

        # balance of hidden units and k. example:
        #  k  units per elm   total hidden units
        #  1  100             100
        #  2  50              100
        #  4  25              100
        #  5  20              100
        "fixed_total_capacity": [
            {
                **common,
                "hidden_units": hidden_units,
                "k": k,
            }
            for k, hidden_units in FIXED_CAPACITY_CONFIGURATIONS
        ],
    }

# combine and remove duplicates of get_experiment_groups
def get_experiment_configurations(best_config):
    groups = get_experiment_groups(best_config)

    unique = {}
    for configurations in groups.values():
        for config in configurations:
            key = (config["hidden_units"], config["k"])
            unique.setdefault(key, config)

    return list(unique.values())



# run model selection in train+validation set to obtain the best values for
# hidden_units, activation and regularization 
# this is done in standard elm only (k=1), otherwise takes too much time :(
# multiple seeds are used to reduce the effects of a lucky/unlucky initialization
# this only runs and stores the results in a file. we later need to read all results to pick the best config.
def run_model_selection(job_id, num_jobs):
    seeds = model_selection_seeds(num_jobs, job_id)
    if not seeds:
        raise ValueError("This job has no model-selection seeds. Reduce --num-jobs.")

    output = RESULTS_DIR / f"model_selection_job_{job_id}.jsonl"
    if output.exists():
        output.unlink()

    for dataset in DATASETS:
        name = dataset.__name__
        X_train, Y_train, X_val, Y_val, _, _ = load_dataset_splits(dataset)
        X_train, X_val, _ = preprocess_data(dataset, X_train, X_val)
        configurations = get_model_selection_configurations()
        total_runs = len(configurations) * len(seeds)
        current_run = 0
        print(f"\nModel selection: {name}; job {job_id}/{num_jobs}; seeds={seeds}")

        for config in configurations:
            for seed in seeds:
                current_run += 1
                metrics = evaluate_validation(config, seed, X_train, Y_train, X_val, Y_val)
                result = {
                    "dataset": name,
                    **config,
                    "split_seed": SPLIT_SEED,
                    "seed": seed,
                    **metrics,
                }
                append_jsonl(output, result)
                print(f"[{current_run}/{total_runs}] {result}", flush=True)

    print(f"Model-selection results saved to {output}")

#given that we ran the models selection runs and have all results (from all jobs) placed in the same folder, 
# this picks the best configuration to run the experiments
def pick_best(selection_results, dataset_name):
    grouped = {}
    for result in selection_results:
        if result["dataset"] != dataset_name:
            continue
        key = (result["hidden_units"], result["regularization"], result["activation"])
        grouped.setdefault(key, []).append(result)
    if not grouped:
        raise ValueError(f"No model-selection results found for {dataset_name}")
    expected_seeds = set(range(
        MODEL_SELECTION_SEED_START,
        MODEL_SELECTION_SEED_START + NUMBER_OF_MODEL_SELECTION_SEEDS
    ))
    for config, rows in grouped.items():
        actual_seeds = {r["seed"] for r in rows}
        if actual_seeds != expected_seeds:
            raise ValueError(
                f"Incorrect model-selection seeds for {dataset_name}, configuration {config}. "
                f"Missing: {sorted(expected_seeds - actual_seeds)}. "
                f"Unexpected: {sorted(actual_seeds - expected_seeds)}."
            )
        if len(rows) != len(actual_seeds):
            raise ValueError(
                f"Duplicate model-selection seeds for {dataset_name}, configuration {config}."
            )
    # end of checks

    candidates = []
    for (hidden_units, regularization, activation), rows in grouped.items():
        candidates.append({
            "hidden_units": hidden_units,
            "regularization": regularization,
            "activation": activation,
            "k": 1,
            "seeds_for_model_selection": len(rows),
            "mean_val_accuracy": float(np.mean([r["val_accuracy"] for r in rows])),
            "std_val_accuracy": float(np.std([r["val_accuracy"] for r in rows], ddof=1)) if len(rows) > 1 else 0.0,
            "mean_training_time": float(np.mean([r["train_fit_time"] for r in rows])),
        })

    # return config with best accuracy and in case of tie, reuturn the "cheapest" 
    return max(candidates, key=lambda c: (
        c["mean_val_accuracy"],
        -c["std_val_accuracy"],
        -c["hidden_units"],
    ))

# now that we know the best config, save it to a file to later be used to actually run the experiments
def aggregate_model_selection(num_jobs):
    all_results = []
    for job_id in range(1, num_jobs + 1):
        path = RESULTS_DIR / f"model_selection_job_{job_id}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Missing model-selection output: {path}")
        all_results.extend(read_jsonl(path))

    best_params = {}
    for dataset in DATASETS:
        name = dataset.__name__
        best_params[name] = pick_best(all_results, name)
        print(f"Selected configuration for {name}: {best_params[name]}")

    save_json(RESULTS_DIR / "best_params.json", best_params)
    print(f"Selected parameters saved to {RESULTS_DIR / 'best_params.json'}")

# we read/use the best config we found via model selection and run experiments 
# by sweeping the parameters defined in get_experiment_configurations
# trainval here is the train set union with validation set - used for the final fit and assessment
# finally, saves the results to a file
def run_experiments(job_id, num_jobs):
    params_path = RESULTS_DIR / "best_params.json"
    if not params_path.exists():
        raise FileNotFoundError("best_params.json is missing. Run all model-selection jobs and aggregate them first.")
    best_params = json.loads(params_path.read_text(encoding="utf-8"))

    seeds = final_assessment_seeds(num_jobs, job_id)
    if not seeds:
        raise ValueError("This job has no final-assessment seeds. Reduce --num-jobs or increase NUMBER_OF_FINAL_SEEDS.")

    output = RESULTS_DIR / f"experiments_job_{job_id}.jsonl"
    if output.exists():
        output.unlink()

    for dataset in DATASETS:
        name = dataset.__name__
        if name not in best_params:
            raise KeyError(f"No selected configuration found for {name}")

        X_train, Y_train, X_val, Y_val, X_test, Y_test = load_dataset_splits(dataset)
        X_trainval = np.concatenate((X_train, X_val), axis=0)
        Y_trainval = np.concatenate((Y_train, Y_val), axis=0)
        X_trainval, _, X_test = preprocess_data(dataset, X_trainval, X_test=X_test)
        
        configurations = get_experiment_configurations(best_params[name])
        total_runs = len(configurations) * len(seeds)
        current_run = 0
        print(f"\nExperiments: {name}; job {job_id}/{num_jobs}; seeds={seeds}")

        for config in configurations:
            for seed in seeds:
                current_run += 1
                metrics = evaluate_test(config, seed, X_trainval, Y_trainval, X_test, Y_test)
                result = {
                    "dataset": name,
                    **config,
                    "split_seed": SPLIT_SEED,
                    "seed": seed,
                    "total_hidden_units": config["hidden_units"] * config["k"],
                    **metrics,
                }
                append_jsonl(output, result)
                print(f"[{current_run}/{total_runs}] {result}", flush=True)

    print(f"Experiment results saved to {output}")

# we ran experiments with many seeds for the same configuration, here we average the results for the seeds
# multiple seeds were used to reduce the effect of lucky/unlucky random initialization
def summarize_experiments(num_jobs):
    results = []
    for job_id in range(1, num_jobs + 1):
        path = RESULTS_DIR / f"experiments_job_{job_id}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Missing experiment output: {path}")
        results.extend(read_jsonl(path))
    best_params = json.loads(
        (RESULTS_DIR / "best_params.json").read_text(encoding="utf-8")
    )

    # Group results by dataset and model configuration.
    grouped_results = {}
    for result in results:
        key = (result["dataset"], result["hidden_units"], result["k"])
        grouped_results.setdefault(key, []).append(result)

    summaries = {}

    for dataset in DATASETS:
        name = dataset.__name__
        groups = get_experiment_groups(best_params[name])
        dataset_summary = {}

        for group_name, configurations in groups.items():
            group_summary = []

            for config in configurations:
                key = (name, config["hidden_units"], config["k"])
                rows = grouped_results.get(key, [])

                # check if we ran all seeds properly
                if len(rows) != NUMBER_OF_FINAL_SEEDS:
                    raise ValueError(
                        f"Expected {NUMBER_OF_FINAL_SEEDS} results for {name}: {config}, "
                        f"but found {len(rows)}"
                    )
                seeds = [r["seed"] for r in rows]
                if len(seeds) != len(set(seeds)):
                    raise ValueError(f"Duplicate seeds found for {name}: {config}")
                expected_seeds = set(range(
                    FINAL_ASSESSMENT_SEED_START,
                    FINAL_ASSESSMENT_SEED_START + NUMBER_OF_FINAL_SEEDS
                ))
                actual_seeds = set(seeds)
                if actual_seeds != expected_seeds:
                    raise ValueError(
                        f"Incorrect final-assessment seeds for {name}: {config}. "
                        f"Missing: {sorted(expected_seeds - actual_seeds)}. "
                        f"Unexpected: {sorted(actual_seeds - expected_seeds)}."
                    )

                accuracies = [r["test_accuracy"] for r in rows]

                group_summary.append({
                    **config,
                    "total_hidden_units": config["hidden_units"] * config["k"],
                    "number_of_seeds": len(rows),
                    "mean_test_accuracy": float(np.mean(accuracies)),
                    "std_test_accuracy": float(np.std(accuracies, ddof=1)) if len(rows) > 1 else 0.0,
                    "mean_trainval_accuracy": float(np.mean([r["trainval_accuracy"] for r in rows])),
                    "mean_training_time": float(np.mean([r["trainval_fit_time"] for r in rows])),
                    "mean_trainval_predict_time": float(np.mean([r["trainval_predict_time"] for r in rows])),
                    "mean_test_predict_time": float(np.mean([r["test_predict_time"] for r in rows])),
                })

            dataset_summary[group_name] = group_summary

        summaries[name] = dataset_summary

    save_json(RESULTS_DIR / "experiment_summary.json", summaries)
    print(f"Summary saved to {RESULTS_DIR / 'experiment_summary.json'}")


## seed division logic to split work in gihub actions
def split_seeds(seeds, job_id, num_jobs):
    if not 1 <= job_id <= num_jobs:
        raise ValueError("job_id must be between 1 and num_jobs")
    start = (job_id - 1) * len(seeds) // num_jobs
    end = job_id * len(seeds) // num_jobs
    return seeds[start:end]
def model_selection_seeds(num_jobs, job_id):
    if num_jobs > NUMBER_OF_MODEL_SELECTION_SEEDS:
        raise ValueError(
            f"num_jobs ({num_jobs}) cannot exceed the number of "
            f"model-selection seeds ({NUMBER_OF_MODEL_SELECTION_SEEDS})."
        )
    seeds = list(range(
        MODEL_SELECTION_SEED_START,
        MODEL_SELECTION_SEED_START + NUMBER_OF_MODEL_SELECTION_SEEDS
    ))
    return split_seeds(seeds, job_id, num_jobs)
def final_assessment_seeds(num_jobs, job_id):
    seeds = list(range(FINAL_ASSESSMENT_SEED_START,
                       FINAL_ASSESSMENT_SEED_START + NUMBER_OF_FINAL_SEEDS))
    return split_seeds(seeds, job_id, num_jobs)

## json stuff
def append_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")
def read_jsonl(path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]
def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Run ELM model selection and voting experiments.")
    parser.add_argument("--phase", required=True,
                        choices=["select", "aggregate-selection", "experiments", "summarize"])
    parser.add_argument("--job-id", type=int, help="Job number, starting at 1.")
    parser.add_argument("--num-jobs", type=int, default=5,
                        help="Number of parallel jobs used to divide the seed lists (default: 5).")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASET_MODULES.keys(),
        default=DEFAULT_DATASETS,
        help="Datasets to process (default: all).",
    )
    
    args = parser.parse_args()

    global DATASETS
    DATASETS = [DATASET_MODULES[name] for name in args.datasets]
    
    if args.num_jobs < 1:
        parser.error("--num-jobs must be at least 1")

    if args.phase in ("experiments", "summarize") and args.num_jobs > NUMBER_OF_FINAL_SEEDS:
        parser.error(
            f"--num-jobs cannot exceed NUMBER_OF_FINAL_SEEDS "
            f"({NUMBER_OF_FINAL_SEEDS}) for phase '{args.phase}'."
        )

    if args.phase in ("select", "experiments"):
        if args.job_id is None:
            parser.error(f"--job-id is required for phase '{args.phase}'")
        if not 1 <= args.job_id <= args.num_jobs:
            parser.error("--job-id must be between 1 and --num-jobs")

    if args.phase == "select":
        run_model_selection(args.job_id, args.num_jobs)
    elif args.phase == "aggregate-selection":
        aggregate_model_selection(args.num_jobs)
    elif args.phase == "experiments":
        run_experiments(args.job_id, args.num_jobs)
    elif args.phase == "summarize":
        summarize_experiments(args.num_jobs)


if __name__ == "__main__":
    main()
