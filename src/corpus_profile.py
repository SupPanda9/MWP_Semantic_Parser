# This script profiles a corpus of math word problems, extracting key features and summarizing the dataset.
import json
import argparse
from collections import Counter, defaultdict
from statistics import mean

def load_corpus(path):
    data = []
    if path.endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
    elif path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        raise ValueError("Unsupported file format. Use .json or .jsonl")
    return data


def complexity_bin(num_vars, num_eqs):
    if num_vars == 1 and num_eqs == 1:
        return "C1"
    elif num_vars <= 2 and num_eqs <= 2:
        return "C2"
    else:
        return "C3"


def profile_problem(p):
    target = p.get("target", {})

    num_variables = len(target.get("variables", {}))
    num_equations = len(target.get("equations", []))
    num_constraints = len(target.get("constraints", []))

    # target_variable
    target_var = target.get("target_variable")
    if isinstance(target_var, list):
        num_targets = len(target_var)
    elif isinstance(target_var, str):
        num_targets = 1
    else:
        num_targets = 0

    has_solution = "solution" in target and bool(target["solution"])

    return {
        "id": p.get("id"),
        "grade": p.get("grade"),
        "problem_type": p.get("problem_type"),
        "num_variables": num_variables,
        "num_equations": num_equations,
        "num_constraints": num_constraints,
        "num_targets": num_targets,
        "has_solution": has_solution,
        "complexity": complexity_bin(num_variables, num_equations),
    }


def summarize(profiles):
    summary = {}

    for field in [
        "num_variables",
        "num_equations",
        "num_constraints",
        "num_targets",
    ]:
        values = [p[field] for p in profiles]
        summary[field] = {
            "mean": round(mean(values), 2),
            "min": min(values),
            "max": max(values),
            "distribution": dict(Counter(values)),
        }

    summary["complexity"] = dict(Counter(p["complexity"] for p in profiles))
    summary["problem_type"] = dict(Counter(p["problem_type"] for p in profiles))
    summary["grade"] = dict(Counter(p["grade"] for p in profiles))
    summary["has_solution"] = dict(Counter(p["has_solution"] for p in profiles))

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to corpus (.json or .jsonl)")
    parser.add_argument("--out_profiles", default="profiles.json")
    parser.add_argument("--out_summary", default="summary.json")
    args = parser.parse_args()

    corpus = load_corpus(args.input)
    profiles = [profile_problem(p) for p in corpus]
    summary = summarize(profiles)

    with open(args.out_profiles, "w", encoding="utf-8") as f:
        json.dump(profiles, f, ensure_ascii=False, indent=2)

    with open(args.out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Processed {len(profiles)} problems.")
    print("Complexity distribution:", summary["complexity"])
    print("Variables distribution:", summary["num_variables"]["distribution"])


if __name__ == "__main__":
    main()
