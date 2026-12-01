"""Choose the final model of a search over several training runs.

A search trains every candidate once, and the result of one training run depends on the random
initialisation, so one run ranks close candidates poorly. This script takes the saved candidates with the
lowest validation error, trains each of them again from scratch with several seeds, using the training
settings of the search's config, and ranks them by their mean validation error. The test errors are
recorded and never used for the choice.

    python select_by_seeds.py -c <config> [--top N] [--seeds S [S ...]] [other options of driver.py]

The options shared with driver.py set up the config as they do for the search (for example the data
directory or the batch size); the bound options have no effect here.

It reads the models the search saved (<checkpoint_dir>/metadatas.json and <checkpoint_dir>/models/*.h5,
written at the end of a search whose save_criteria is not "none") and writes
<checkpoint_dir>/selection.json and <checkpoint_dir>/selection.csv.
"""
import csv
import json
import logging
import os
import statistics

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
import keras
import tensorflow as tf

from driver import _CONFIGS, _merge_json_defaults, build_parser, load_setup
from uNAS.model_trainer import ModelTrainer


def mean_and_std(values):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def main():
    parser = build_parser()
    parser.prog = "select_by_seeds.py"
    parser.description = ("Train the best saved candidates of a search again with several seeds and "
                          "rank them by their mean validation error.")
    parser.add_argument("--top", type=int, default=12, metavar="N",
                        help="Number of saved candidates to train again, lowest validation error first "
                             "(default: 12).")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], metavar="S",
                        help="Seeds of the training runs (default: 0 1 2 3 4).")
    args = _merge_json_defaults(parser.parse_args(), parser)
    if args.config not in _CONFIGS:
        parser.error(f"a config is required. Choose from: {', '.join(_CONFIGS)}")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    log = logging.getLogger("Selection")
    for gpu in tf.config.experimental.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    setup = load_setup(args)
    folder = setup["config"]["search_config"].checkpoint_dir
    with open(os.path.join(folder, "metadatas.json")) as f:
        saved = json.load(f)
    shortlist = sorted(saved, key=lambda m: m["val_error"])[:args.top]
    trainer = ModelTrainer(setup["config"]["training_config"])
    log.info(f"Training {len(shortlist)} of {len(saved)} saved candidates with seeds {args.seeds}.")

    candidates = []
    for m in shortlist:
        path = os.path.join(folder, "models", m["model_name"])
        runs = []
        for seed in args.seeds:
            keras.utils.set_random_seed(seed)
            model = keras.models.clone_model(keras.models.load_model(path, compile=False))  # new weights
            result = trainer.train_and_eval(model)
            runs.append({"seed": seed, "val_error": float(result["val_error"]),
                         "test_error": float(result["test_error"])})
            del model
            keras.backend.clear_session()
        val_mean, val_std = mean_and_std([r["val_error"] for r in runs])
        test_mean, test_std = mean_and_std([r["test_error"] for r in runs])
        candidates.append({"model_name": m["model_name"], "search_val_error": m["val_error"],
                           "pmu": m["pmu"], "ms": m["ms"], "macs": m["macs"],
                           "mean_val_error": val_mean, "std_val_error": val_std,
                           "mean_test_error": test_mean, "std_test_error": test_std, "runs": runs})
        log.info(f"{m['model_name']}: validation error {val_mean:.4f} +/- {val_std:.4f}")

    candidates.sort(key=lambda c: c["mean_val_error"])
    with open(os.path.join(folder, "selection.json"), "w") as f:
        json.dump({"config": args.config, "seeds": args.seeds, "chosen": candidates[0]["model_name"],
                   "candidates": candidates}, f, indent=4)
    with open(os.path.join(folder, "selection.csv"), "w", newline="") as f:
        fields = [k for k in candidates[0] if k != "runs"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: c[k] for k in fields} for c in candidates)
    log.info(f"Chosen: {candidates[0]['model_name']} (results in {folder}/selection.json)")


if __name__ == "__main__":
    main()
