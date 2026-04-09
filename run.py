"""Phoenix RecSys - Task Runner

==========================================================
  Full Pipeline (python run.py all):
==========================================================

  Step 1: generate-data     Generate synthetic training data
           |                 -> data/train/  data/val/  data/embeddings/
  Step 2: train-retrieval   Train two-tower retrieval model
           |                 -> checkpoints/retrieval/best_model.pt
  Step 3: build-index       Encode all items + build FAISS index
           |                 -> models/retrieval/faiss.index
  Step 4: train-ranking     Train candidate-isolated transformer ranker
           |                 -> checkpoints/ranking/best_model.pt
  Step 5: export            Export ranking model for serving
           |                 -> models/ranking/ranker.pt
  Step 6: inference         Test recommendation for a user
                              -> prints top-K recommendations

==========================================================
  Commands:
==========================================================

  python run.py all                     Run full pipeline (Step 1-6)
  python run.py all --small             Run full pipeline with small config (CPU fast test)

  python run.py generate-data           Step 1: Generate data
  python run.py train-retrieval         Step 2: Train retrieval model
  python run.py build-index             Step 3: Build FAISS index
  python run.py train-ranking           Step 4: Train ranking model
  python run.py export                  Step 5: Export models
  python run.py inference --user-id 42  Step 6: Run inference

  python run.py serve                   Start FastAPI server (POST /recommend)
  python run.py test                    Run unit tests
  python run.py evaluate                Offline evaluation
"""

import os
import subprocess
import sys
from pathlib import Path

# Always run from project root, no matter where this script is called from
PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)

PY = sys.executable

# ── Config selection ────────────────────────────────────────────────
# --small flag switches to small config for CPU testing
SMALL = "--small" in sys.argv
if SMALL:
    sys.argv.remove("--small")

CONFIG = "configs/model_config_small.yaml" if SMALL else "configs/model_config.yaml"
SERVING_CONFIG = "configs/serving_config.yaml"

DATA_ARGS = (["--num-users", "200", "--num-items", "1000", "--avg-interactions", "5",
              "--output-dir", "data_small"]
             if SMALL else
             ["--num-users", "10000", "--num-items", "50000", "--output-dir", "data"])

# ── Task definitions ────────────────────────────────────────────────
TASKS = {
    # Step 1: Generate training data
    "generate-data": {
        "desc": "Step 1/6  Generate synthetic training data",
        "cmd": [PY, "scripts/generate_synthetic_data.py"] + DATA_ARGS,
    },
    # Step 2: Train retrieval model (two-tower + InfoNCE)
    "train-retrieval": {
        "desc": "Step 2/6  Train two-tower retrieval model",
        "cmd": [PY, "-m", "src.training.retrieval_trainer", "--config", CONFIG],
    },
    # Step 3: Encode all items -> build FAISS ANN index
    "build-index": {
        "desc": "Step 3/6  Build FAISS index from item embeddings",
        "cmd": [PY, "scripts/build_index.py", "--config", CONFIG,
                "--checkpoint", "checkpoints/retrieval/best_model.pt",
                "--output", "models/retrieval/faiss.index", "--device", "cpu"],
    },
    # Step 4: Train ranking model (candidate-isolated transformer)
    "train-ranking": {
        "desc": "Step 4/6  Train candidate-isolated transformer ranker",
        "cmd": [PY, "-m", "src.training.ranking_trainer", "--config", CONFIG],
    },
    # Step 5: Export ranking model for serving
    "export": {
        "desc": "Step 5/6  Export ranking model",
        "cmd": [PY, "scripts/export_onnx.py", "--model-config", CONFIG,
                "--config", SERVING_CONFIG,
                "--checkpoint", "checkpoints/ranking/best_model.pt",
                "--output-dir", "models/ranking"],
    },
    # Step 6: Test inference
    "inference": {
        "desc": "Step 6/6  Run recommendation inference",
        "cmd": [PY, "scripts/inference.py", "--config", CONFIG],
    },
    # ── Utility tasks ──
    "serve": {
        "desc": "Start FastAPI recommendation server on port 8000",
        "cmd": [PY, "-m", "uvicorn", "src.serving.api:app", "--host", "127.0.0.1", "--port", "8000"],
        "env": {"MODEL_CONFIG": CONFIG},
    },
    "test": {
        "desc": "Run unit tests",
        "cmd": [PY, "-m", "pytest", "tests/", "-v"],
    },
    "evaluate": {
        "desc": "Run offline evaluation on validation set",
        "cmd": [PY, "scripts/evaluate_offline.py", "--config", CONFIG],
    },
    "backfill": {
        "desc": "Backfill feature store from parquet data",
        "cmd": [PY, "scripts/backfill_features.py"],
    },
}

# ── Pipeline order ──────────────────────────────────────────────────
PIPELINE = [
    "generate-data",
    "train-retrieval",
    "build-index",
    "train-ranking",
    "export",
    "inference",
]


def run_task(name: str, extra_args: list[str] | None = None) -> int:
    if name not in TASKS:
        print(f"  Unknown task: {name}")
        print(f"  Available: {', '.join(TASKS)}, all")
        return 1

    task = TASKS[name]
    cmd = task["cmd"]
    if extra_args:
        cmd = cmd + extra_args

    config_label = "SMALL/CPU" if SMALL else "FULL/GPU"

    print()
    print(f"  {'='*58}")
    print(f"  {task['desc']}  [{config_label}]")
    print(f"  {'='*58}")
    print(f"  > {' '.join(cmd)}")
    print()

    env = {**os.environ, **task.get("env", {})}
    result = subprocess.run(cmd, env=env)

    if result.returncode != 0:
        print(f"\n  [FAILED] {name} (exit code {result.returncode})")
    else:
        print(f"\n  [OK] {name}")
    return result.returncode


def print_help():
    print(__doc__)
    mode = "SMALL (CPU)" if SMALL else "FULL (GPU)"
    print(f"  Current mode: {mode}")
    print(f"  Config: {CONFIG}")
    print()


def main():
    if len(sys.argv) < 2:
        print_help()
        return

    task = sys.argv[1]

    # Collect extra args (skip task name and --small which was already consumed)
    extra = [a for a in sys.argv[2:] if a != "--small"]

    if task == "help":
        print_help()
        return

    if task == "all":
        mode = "SMALL/CPU" if SMALL else "FULL/GPU"
        print()
        print(f"  {'#'*58}")
        print(f"  #  Full Pipeline  [{mode}]")
        print(f"  #  Config: {CONFIG}")
        print(f"  #")
        print(f"  #  1. generate-data    -> training data")
        print(f"  #  2. train-retrieval  -> retrieval model")
        print(f"  #  3. build-index      -> FAISS index")
        print(f"  #  4. train-ranking    -> ranking model")
        print(f"  #  5. export           -> serving model")
        print(f"  #  6. inference        -> test recommendation")
        print(f"  {'#'*58}")

        for i, step in enumerate(PIPELINE):
            # inference step needs --user-id
            step_extra = extra
            if step == "inference" and "--user-id" not in extra:
                step_extra = ["--user-id", "42", "--top-k", "10"] + extra

            code = run_task(step, step_extra)
            if code != 0:
                print(f"\n  Pipeline STOPPED at step {i+1}/{len(PIPELINE)}: {step}")
                sys.exit(code)

        print()
        print(f"  {'='*58}")
        print(f"  Full pipeline completed!  [{mode}]")
        print(f"  {'='*58}")
        print()
        print(f"  Next steps:")
        print(f"    python run.py inference --user-id <ID> --top-k 10")
        print(f"    python run.py serve   (then POST /recommend)")
        print()
    else:
        sys.exit(run_task(task, extra))


if __name__ == "__main__":
    main()
