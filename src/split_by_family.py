# This script takes a corpus of math word problems and splits it into train/dev/test sets based on "families" of examples.
import json
import random
import argparse
from collections import defaultdict


def get_family_id(example_id: str) -> str:
    if "_L" in example_id:
        return example_id.split("_L")[0]
    return example_id


# For the original non-derived examples, the ID does not contain "_L"
def is_gold(example_id: str) -> bool:
    return "_L" not in example_id


def main(args):
    random.seed(args.seed)

    # Load corpus
    with open(args.input, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]

    # Group by family
    families = defaultdict(list)
    for ex in data:
        fam_id = get_family_id(ex["id"])
        families[fam_id].append(ex)

    family_ids = list(families.keys())
    random.shuffle(family_ids)

    n_total = len(family_ids)
    n_train = int(n_total * args.train_ratio)
    n_dev = int(n_total * args.dev_ratio)

    train_fams = set(family_ids[:n_train])
    dev_fams = set(family_ids[n_train : n_train + n_dev])
    test_fams = set(family_ids[n_train + n_dev :])

    splits = {"train": [], "dev": [], "test": []}

    for fam_id, examples in families.items():
        if fam_id in train_fams:
            splits["train"].extend(examples)

        elif fam_id in dev_fams:
            splits["dev"].extend(examples)

        else:  # only originals, not the family of examples
            gold_only = [ex for ex in examples if is_gold(ex["id"])]
            splits["test"].extend(gold_only)

    # Write outputs
    for split, examples in splits.items():
        out_path = f"{args.output_prefix}_{split}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    # Summary
    print("Split summary:")
    for split, examples in splits.items():
        print(f"{split}: {len(examples)} examples")

    print(
        f"Families: train={len(train_fams)}, dev={len(dev_fams)}, test={len(test_fams)}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="data\combined_corpus.jsonl")
    parser.add_argument("--output_prefix", default="split")
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--dev_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    main(args)
