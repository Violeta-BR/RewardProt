#!/usr/bin/env python3
import argparse
import json
import shlex
import sys


def pick_required(data, path):
    value = data
    for key in path.split('.'):
        if isinstance(value, dict) and key in value:
            value = value[key]
        else:
            raise KeyError(path)
    return value


def pick_optional(data, path):
    value = data
    for key in path.split('.'):
        if isinstance(value, dict) and key in value:
            value = value[key]
        else:
            return None
    return value


def emit(name, value):
    return f"{name}={shlex.quote(str(value))}"


def main():
    parser = argparse.ArgumentParser(description="Export required bio-eval config values as shell assignments.")
    parser.add_argument("--config", required=True, help="Path to experiment config.json")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    required_paths = {
        "DEFAULT_GEN_NUM_ROUNDS": "generation.num_rounds",
        "DEFAULT_GEN_MAX_NEW_TOKENS": "generation.max_new_tokens",
        "DEFAULT_GEN_TOP_P": "generation.top_p",
        "DEFAULT_GEN_TEMPERATURE": "generation.temperature",
        "DEFAULT_GEN_REPETITION_PENALTY": "generation.repetition_penalty",
        "DEFAULT_GEN_TARGET_VALID_SEQUENCES": "generation.target_valid_sequences",
        "DEFAULT_IDENTITY_BACKEND": "training.identity_backend",
        "DEFAULT_MMSEQS_MIN_SEQ_ID": "training.mmseqs_min_seq_id",
        "DEFAULT_MMSEQS_MIN_COVERAGE": "training.mmseqs_min_coverage",
        "DEFAULT_MMSEQS_THREADS": "training.mmseqs_threads",
        "DEFAULT_CLUSTER_IDENTITY_THRESHOLD": "training.identity_threshold",
    }

    missing = []
    assignments = []
    for env_name, key_path in required_paths.items():
        try:
            value = pick_required(data, key_path)
        except KeyError:
            missing.append(key_path)
            continue
        assignments.append(emit(env_name, value))

    max_iterations = pick_optional(data, "max_iterations")
    if max_iterations is None:
        max_iterations = pick_optional(data, "training.max_iterations")
    if max_iterations is None:
        max_iterations = pick_optional(data, "generation.num_rounds")
    if max_iterations is None:
        missing.append("max_iterations|training.max_iterations|generation.num_rounds")
    else:
        try:
            max_iterations = int(max_iterations)
        except (TypeError, ValueError):
            print(
                f"ERROR: max_iterations from config must be an integer, got: {max_iterations}",
                file=sys.stderr,
            )
            return 1
        assignments.append(emit("CONFIG_MAX_ITERATIONS", max_iterations))

    if missing:
        print("ERROR: Missing required config key(s): " + ", ".join(missing), file=sys.stderr)
        return 1

    print("\n".join(assignments))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())