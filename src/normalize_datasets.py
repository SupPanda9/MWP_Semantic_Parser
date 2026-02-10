import json

# This script normalizes the dataset by ensuring that all solution values are strings
# change values for the two other sets
INPUT = "data/mwp_dev.jsonl"
OUTPUT = "mwp_dev_strings.jsonl"

with open(INPUT, "r", encoding="utf-8") as fin, open(
    OUTPUT, "w", encoding="utf-8"
) as fout:

    for line in fin:
        obj = json.loads(line)

        sol = obj.get("target", {}).get("solution", {})
        for k, v in sol.items():
            if not isinstance(v, str):
                sol[k] = str(v)

        fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
 