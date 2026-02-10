import json
import sympy
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
)


# Parsing & Solving
TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application,)


def get_complexity(num_vars, num_eqs):
    """Определя сложността на задачата (C1, C2, C3)."""
    if num_vars == 1 and num_eqs == 1:
        return "C1"
    elif num_vars <= 2 and num_eqs <= 2:
        return "C2"
    else:
        return "C3"


def robust_parse(expr_str):
    if expr_str is None:
        return None

    expr_str = str(expr_str)

    try:
        clean_expr = expr_str.replace(",", ".")
        return parse_expr(clean_expr, transformations=TRANSFORMATIONS)
    except Exception:
        return None


def solve_system_for_target(equations_list, target_var_name, constraints_list=None):
    try:
        if not equations_list or not target_var_name:
            return None
        target_sym = sympy.Symbol(target_var_name)
        sym_eqs = []
        all_vars = {target_sym}

        for eq_str in equations_list:
            if "=" not in eq_str:
                continue
            lhs_str, rhs_str = eq_str.split("=", 1)
            lhs, rhs = robust_parse(lhs_str.strip()), robust_parse(rhs_str.strip())
            if lhs is None or rhs is None:
                continue
            sym_eqs.append(lhs - rhs)
            all_vars.update(lhs.free_symbols | rhs.free_symbols)

        solutions = sympy.solve(sym_eqs, list(all_vars), dict=True)
        if not solutions:
            return None

        valid_solutions = []

        if constraints_list:
            parsed_constraints = []
            for c_str in constraints_list:
                try:
                    c_expr = parse_expr(
                        c_str.replace("=", "=="), transformations=TRANSFORMATIONS
                    )
                    parsed_constraints.append(c_expr)
                except:
                    pass

            for sol in solutions:
                if target_sym not in sol:
                    continue
                val = sol[target_sym]

                is_valid = True
                for c_expr in parsed_constraints:
                    try:
                        check = c_expr.subs(target_sym, val)
                        if check == False:
                            is_valid = False
                            break
                    except:
                        pass
                if is_valid:
                    valid_solutions.append(val)
        else:
            valid_solutions = [s[target_sym] for s in solutions if target_sym in s]

        if valid_solutions:
            pos_sols = [v for v in valid_solutions if v.is_real and v > 0]
            if pos_sols:
                return sympy.simplify(pos_sols[0])
            return sympy.simplify(valid_solutions[0])

        return None
    except Exception:
        return None


# Evaluation
def evaluate_mwp(model_output_file, gt_file, model_label="Model"):
    gt_data = {}
    with open(gt_file, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            gt_data[item["id"]] = item

    results = []
    with open(model_output_file, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            prob_id = item["id"]
            if prob_id not in gt_data:
                continue

            gt_item = gt_data[prob_id]
            pred_item = item.get("parsed_json")

            metrics = {
                "id": prob_id,
                "model": model_label,
                "grade": gt_item.get("grade"),
                "problem_type": gt_item.get("problem_type"),
                "complexity": "Unknown",
                "text_length": 0,
                "valid_json": bool(pred_item),
                "logic_acc": False,
                "answer_acc": False,
                "constraint_acc": False,
                "gt_solved": False,
                "pred_solved": False,
                "arithmetic_fail": False,
            }

            if pred_item and "target" in pred_item:
                p_target = pred_item["target"]
                g_target = gt_item["target"]

                num_vars = len(g_target.get("variables", {}))
                num_eqs = len(g_target.get("equations", []))
                metrics["complexity"] = get_complexity(num_vars, num_eqs)

                text_content = gt_item.get("text", "")
                metrics["text_length"] = len(text_content.split())

                g_con = set(
                    [c.replace(" ", "") for c in g_target.get("constraints", [])]
                )
                p_con = set(
                    [c.replace(" ", "") for c in p_target.get("constraints", [])]
                )

                if g_con == p_con:
                    metrics["constraint_acc"] = True
                if g_con and g_con.issubset(p_con):
                    metrics["constraint_acc"] = True

                g_res = solve_system_for_target(
                    g_target["equations"],
                    g_target["target_variable"],
                    g_target.get("constraints", []),
                )
                p_res = solve_system_for_target(
                    p_target.get("equations", []),
                    g_target["target_variable"],
                    g_target.get("constraints", []),
                )

                metrics["gt_solved"] = g_res is not None
                metrics["pred_solved"] = p_res is not None

                if g_res is not None and p_res is not None:
                    try:
                        if sympy.simplify(g_res - p_res) == 0:
                            metrics["logic_acc"] = True
                    except:
                        pass

                g_sol = robust_parse(
                    g_target["solution"].get(g_target["target_variable"])
                )
                p_sol = robust_parse(
                    p_target.get("solution", {}).get(
                        p_target.get("target_variable", "x")
                    )
                )

                if g_sol is not None and p_sol is not None:
                    try:
                        if sympy.simplify(g_sol - p_sol) == 0:
                            metrics["answer_acc"] = True
                    except:
                        pass

                metrics["arithmetic_fail"] = (
                    metrics["logic_acc"] and not metrics["answer_acc"]
                )

            results.append(metrics)

    return pd.DataFrame(results)


# Visualizations
def generate_visualizations(df):
    sns.set_theme(style="whitegrid")

    # 1. Logic vs Answer Accuracy per Model
    plt.figure(figsize=(10, 6))
    stats = df.groupby("model")[["logic_acc", "answer_acc"]].mean() * 100
    stats.plot(kind="bar", ax=plt.gca(), color=["#4C72B0", "#55A868"])
    plt.title("Logic vs Answer Accuracy by Model")
    plt.ylabel("Accuracy (%)")
    plt.xticks(rotation=0)
    plt.legend(["Logic Accuracy", "Answer Accuracy"])
    plt.tight_layout()
    plt.savefig("figures/logic_vs_answer.png")

    # 2. Arithmetic Fail Rate
    plt.figure(figsize=(8, 5))
    fail_rate = df.groupby("model")["arithmetic_fail"].mean() * 100
    fail_rate.plot(kind="barh", color="#C44E52")
    plt.title("Arithmetic Fail Rate (Logic OK, Answer Wrong)")
    plt.xlabel("Percentage (%)")
    plt.tight_layout()
    plt.savefig("figures/arithmetic_fail_rate.png")

    # 3. Logic Accuracy by Grade
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df, x="grade", y="logic_acc", hue="model", errorbar=None)
    plt.title("Logic Accuracy by Grade")
    plt.ylabel("Accuracy")
    plt.xlabel("Grade")
    plt.tight_layout()
    plt.savefig("figures/logic_by_grade.png")

    # 4. Logic Accuracy by Problem Type
    plt.figure(figsize=(12, 6))
    sns.barplot(data=df, x="problem_type", y="logic_acc", hue="model", errorbar=None)
    plt.title("Logic Accuracy by Problem Type")
    plt.ylabel("Accuracy")
    plt.xlabel("Problem Type")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("figures/logic_by_problem_type.png")

    # 5. Performance Breakdown
    plt.figure(figsize=(10, 6))

    df["Outcome"] = "Wrong Logic"
    df.loc[df["logic_acc"] & ~df["answer_acc"], "Outcome"] = (
        "Logic OK, Answer Wrong (Arithmetic Fail)"
    )
    df.loc[df["logic_acc"] & df["answer_acc"], "Outcome"] = "Correct Logic & Answer"

    breakdown = df.groupby(["model", "Outcome"]).size().unstack(fill_value=0)
    breakdown_pct = breakdown.div(breakdown.sum(axis=1), axis=0) * 100

    cols_order = [
        "Correct Logic & Answer",
        "Logic OK, Answer Wrong (Arithmetic Fail)",
        "Wrong Logic",
    ]
    for col in cols_order:
        if col not in breakdown_pct.columns:
            breakdown_pct[col] = 0
    breakdown_pct = breakdown_pct[cols_order]

    colors = ["#55A868", "#DD8452", "#C44E52"]

    breakdown_pct.plot(kind="bar", stacked=True, ax=plt.gca(), color=colors)
    plt.title("Performance Breakdown by Model")
    plt.ylabel("Percentage (%)")
    plt.xticks(rotation=0)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig("figures/performance_breakdown.png")

    # 6. Constraint Accuracy
    plt.figure(figsize=(8, 6))
    sns.barplot(data=df, x="model", y="constraint_acc", hue="model", errorbar=None)
    plt.title("Constraint Accuracy by Model")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.0)
    plt.tight_layout()
    plt.savefig("figures/constraint_accuracy.png")

    # 7. Logic Accuracy by Complexity
    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=df[df["complexity"] != "Unknown"],
        x="complexity",
        y="logic_acc",
        hue="model",
        errorbar=None,
        order=["C1", "C2", "C3"],
    )
    plt.title("Logic Accuracy by Complexity Level")
    plt.ylabel("Accuracy")
    plt.xlabel("Complexity Level (C1=Simple, C3=Complex)")
    plt.tight_layout()
    plt.savefig("figures/logic_by_complexity.png")

    # 8. Logic Accuracy by Text Length (Binning)
    if "text_length" in df.columns:
        plt.figure(figsize=(10, 6))
        df["len_bin"] = pd.cut(
            df["text_length"],
            bins=[0, 30, 60, 1000],
            labels=["Short (<30 words)", "Medium (30-60 words)", "Long (>60 words)"],
        )
        sns.barplot(data=df, x="len_bin", y="logic_acc", hue="model", errorbar=None)
        plt.title("Logic Accuracy by Text Length")
        plt.ylabel("Logic Accuracy")
        plt.xlabel("Text Length")
        plt.tight_layout()
        plt.savefig("figures/logic_by_length.png")


# Main Evaluation Loop
models_to_evaluate = [
    ("outputs/fine_tune_3.2-3B/raw_finetuned_3.2-3B.jsonl", "3.2-3B FT"),
    ("outputs/fine_tune_3-8B/raw_finetuned_3-8B.jsonl", "3-8B FT"),
    ("outputs/baseline_3-8B/raw_baseline_3-8B.jsonl", "3-8B Baseline"),
]

all_dfs = []
for path, label in models_to_evaluate:
    print(f"Evaluating {label}...")
    df = evaluate_mwp(path, "data/mwp_test_strings.jsonl", label)
    all_dfs.append(df)

full_df = pd.concat(all_dfs, ignore_index=True)

# Summary Table of aggregate metrics
summary = (
    full_df.groupby("model").agg(
        {
            "valid_json": "mean",
            "logic_acc": "mean",
            "answer_acc": "mean",
            "constraint_acc": "mean",
            "arithmetic_fail": "mean",
            "gt_solved": "mean",
            "pred_solved": "mean",
        }
    )
    * 100
)

print("\n Final evaluation results (%):")
print(summary)

# Generate plots
generate_visualizations(full_df)
print("\n All plots generated and saved to 'figures/' directory as PNG files.")
