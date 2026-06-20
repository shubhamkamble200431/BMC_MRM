import pandas as pd
from pathlib import Path

GOLD_NG_FILE = "data/Arbitrator Abstract Screening sheet_NG.xlsx"
LLM_DIR      = Path("data/llm_outputs/stage3")
OUTPUT_CSV   = "results/stage3/AllLLMs_Stage3_Metrics_GoldB_NG.csv"

LLM_FILES = {
    "Gemini":  LLM_DIR / "Gemini-3.0_Stage3.xlsx",
    "GPT":     LLM_DIR / "GPT-5.0_Stage3.xlsx",
    "Mistral": LLM_DIR / "Mistral-Med-3_Stage3.xlsx",
    "Sonnet":  LLM_DIR / "Sonnet-4.5_Stage3.xlsx",
}

ID_COLS = ["PMID", "DOI", "Title"]


def norm(val):
    if pd.notna(val):
        s = str(val).strip().lower().replace(".0", "")
        if s and s not in ("none", "nan"):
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
    universe = pd.read_excel(GOLD_NG_FILE, sheet_name="Abs.screening sheet")
    studies  = pd.read_excel(GOLD_NG_FILE, sheet_name="134 studies")

    match_col = "Matching" if "Matching" in studies.columns else studies.columns[0]
    selected  = studies[studies[match_col].str.strip().str.lower() == "selected for full screening"]

    sel_lkp = build_lookup(selected, ["DOI", "Title"])
    selected_idx = set()
    for uid, urow in universe.iterrows():
        for ident in get_ids(urow, ID_COLS):
            if ident in sel_lkp:
                selected_idx.add(uid)
                break

    gold_inc = universe.loc[list(selected_idx)].reset_index(drop=True)
    gold_exc = universe.drop(index=list(selected_idx)).reset_index(drop=True)
    gold_inc_lkp = build_lookup(gold_inc, ID_COLS)
    gold_exc_lkp = build_lookup(gold_exc, ID_COLS)

    print(f"Gold B — Universe: {len(universe)}  Included: {len(gold_inc)}  Excluded: {len(gold_exc)}")

    results, llm_dfs = [], []

    for llm_name, path in LLM_FILES.items():
        if not path.exists():
            print(f"  [Skip] {path}")
            continue
        df = pd.read_excel(path)
        df = df[df["Abstract"].notna() & (df["Abstract"].astype(str).str.strip() != "")].copy()
        df = df.drop_duplicates(subset=["Title"]).reset_index(drop=True)
        df["LLM"] = llm_name
        llm_dfs.append(df)

        tp = count_matches(df, gold_inc_lkp)
        fp = count_matches(df, gold_exc_lkp)
        fn = len(gold_inc) - tp
        tn = len(gold_exc) - fp
        m  = compute_metrics(tp, fp, fn, tn)
        results.append({"Stage": "Stage3_NG", "LLM": llm_name, "LLM_Included": len(df),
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
        results.append({"Stage": "Stage3_NG", "LLM": "Combined (All 4)", "LLM_Included": len(combined),
                         "Gold_Included": len(gold_inc), "Gold_Excluded": len(gold_exc),
                         "TP": tp, "FP": fp, "FN": fn, "TN": tn, **m})

    pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved → {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
