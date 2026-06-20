import pandas as pd
from pathlib import Path

GOLD_FILE  = "data/Gold_Standard.xlsx"
LLM_DIR    = Path("data/llm_outputs/stage2")
OUTPUT_CSV = "results/stage2/AllLLMs_Stage2_Metrics.csv"

LLM_FILES = {
    "Gemini":  LLM_DIR / "Gemini-3.0_Stage2.xlsx",
    "GPT":     LLM_DIR / "GPT-5.0_Stage2.xlsx",
    "Mistral": LLM_DIR / "Mistral-Med-3_Stage2.xlsx",
    "Sonnet":  LLM_DIR / "Sonnet-4.5_Stage2.xlsx",
}

ID_COLS = ["PMID", "DOI", "Title"]


def norm(val):
    if pd.notna(val):
        s = str(val).strip().lower().replace(".0", "")
        if s and "http" not in s:
            return s
    return None


def get_ids(row, cols):
    return {norm(row.get(c)) for c in cols if norm(row.get(c))}


def build_lookup(df, cols):
    lookup = {}
    for idx, row in df.iterrows():
        for ident in get_ids(row, cols):
            lookup.setdefault(ident, idx)
    return lookup


def count_matches(llm_df, gold_lookup):
    matched = set()
    for _, row in llm_df.iterrows():
        for ident in get_ids(row, ID_COLS):
            if ident in gold_lookup:
                matched.add(gold_lookup[ident])
    return len(matched)


def compute_metrics(tp, fp, fn, tn):
    return {
        "Sensitivity": round(tp / (tp + fn), 4) if (tp + fn) else 0,
        "Specificity": round(tn / (tn + fp), 4) if (tn + fp) else 0,
        "PPV":         round(tp / (tp + fp), 4) if (tp + fp) else 0,
        "NPV":         round(tn / (tn + fn), 4) if (tn + fn) else 0,
    }


def main():
    ts = pd.read_excel(GOLD_FILE, sheet_name="Title screening")
    ts["Arbitrator_decision"] = ts["Arbitrator_decision"].str.strip().str.lower()
    gold_inc = ts[ts["Arbitrator_decision"] == "selected for ar"].reset_index(drop=True)
    gold_exc = ts[ts["Arbitrator_decision"] != "selected for ar"].reset_index(drop=True)
    gold_inc_lkp = build_lookup(gold_inc, ID_COLS)
    gold_exc_lkp = build_lookup(gold_exc, ID_COLS)

    print(f"Gold: Included={len(gold_inc)}  Excluded={len(gold_exc)}  Universe={len(ts)}")

    results, llm_dfs = [], []

    for llm_name, path in LLM_FILES.items():
        if not path.exists():
            print(f"  [Skip] {path}")
            continue
        df = pd.read_excel(path).drop_duplicates(subset=["Title"]).reset_index(drop=True)
        df["LLM"] = llm_name
        llm_dfs.append(df)

        tp = count_matches(df, gold_inc_lkp)
        fp = count_matches(df, gold_exc_lkp)
        fn = len(gold_inc) - tp
        tn = len(gold_exc) - fp
        m  = compute_metrics(tp, fp, fn, tn)
        results.append({"Stage": "Stage2", "LLM": llm_name, "LLM_Included": len(df),
                         "Gold_Included": len(gold_inc), "Gold_Excluded": len(gold_exc),
                         "TP": tp, "FP": fp, "FN": fn, "TN": tn, **m})
        print(f"  {llm_name}: Sens={m['Sensitivity']} Spec={m['Specificity']} PPV={m['PPV']} NPV={m['NPV']}")

    if llm_dfs:
        combined = pd.concat(llm_dfs, ignore_index=True).drop_duplicates(subset=["Title"])
        tp = count_matches(combined, gold_inc_lkp)
        fp = count_matches(combined, gold_exc_lkp)
        fn = len(gold_inc) - tp
        tn = len(gold_exc) - fp
        m  = compute_metrics(tp, fp, fn, tn)
        results.append({"Stage": "Stage2", "LLM": "Combined (All 4)", "LLM_Included": len(combined),
                         "Gold_Included": len(gold_inc), "Gold_Excluded": len(gold_exc),
                         "TP": tp, "FP": fp, "FN": fn, "TN": tn, **m})
        print(f"  Combined: Sens={m['Sensitivity']} Spec={m['Specificity']} PPV={m['PPV']} NPV={m['NPV']}")

    pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved → {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
