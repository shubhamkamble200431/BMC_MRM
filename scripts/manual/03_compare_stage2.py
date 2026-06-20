import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import PatternFill
from pathlib import Path

GOLD_FILE = "data/Gold_Standard.xlsx"
LLM_DIR   = Path("data/llm_outputs/stage2")
OUT_DIR   = Path("results/stage2")
OUT_DIR.mkdir(parents=True, exist_ok=True)

LLM_FILES = {
    "GPT":     LLM_DIR / "GPT-5.0_Stage2.xlsx",
    "Gemini":  LLM_DIR / "Gemini-3.0_Stage2.xlsx",
    "Sonnet":  LLM_DIR / "Sonnet-4.5_Stage2.xlsx",
    "Mistral": LLM_DIR / "Mistral-Med-3_Stage2.xlsx",
}

FILL_GREEN = PatternFill(fill_type="solid", fgColor="00C0504D")
FILL_RED   = PatternFill(fill_type="solid", fgColor="00FF0000")
ID_COLS    = ["PMID", "DOI", "Title"]


def norm(val):
    if pd.notna(val):
        s = str(val).strip().lower().replace(".0", "")
        for pfx in ("https://doi.org/", "http://doi.org/", "doi.org/"):
            if s.startswith(pfx):
                s = s[len(pfx):]
        if s and s not in ("none", "nan"):
            return s
    return None


def build_set(df, cols):
    ids = set()
    for _, row in df.iterrows():
        for c in cols:
            v = norm(row.get(c))
            if v:
                ids.add(v)
    return ids


def row_ids(row, cols):
    return {norm(row.get(c)) for c in cols if norm(row.get(c))}


def main():
    ts = pd.read_excel(GOLD_FILE, sheet_name="Title screening")
    ts["Arbitrator_decision"] = ts["Arbitrator_decision"].str.strip().str.lower()
    gold_ids = build_set(ts[ts["Arbitrator_decision"] == "selected for ar"], ID_COLS)

    superset_rows = []

    for model, path in LLM_FILES.items():
        if not path.exists():
            print(f"  [Skip] {path} not found")
            continue

        df = pd.read_excel(path).drop_duplicates(subset=["Title"]).reset_index(drop=True)
        in_abstract = []
        for _, row in df.iterrows():
            matched = bool(row_ids(row, ID_COLS) & gold_ids)
            in_abstract.append("Yes" if matched else "No")
            if not matched:
                superset_rows.append(row.to_dict())

        df["In_Abstract_File"] = in_abstract
        out_path = OUT_DIR / f"{model}_Stage2_verified.xlsx"
        df.to_excel(out_path, index=False)

        wb = load_workbook(out_path)
        ws = wb.active
        hdr = {cell.value: cell.column for cell in ws[1]}
        col = hdr.get("In_Abstract_File")
        if col:
            for r in range(2, ws.max_row + 1):
                val = ws.cell(r, col).value
                ws.cell(r, col).fill = FILL_GREEN if val == "Yes" else FILL_RED
        wb.save(out_path)
        print(f"  {model}: {sum(v=='Yes' for v in in_abstract)} in gold / {len(df)} total → {out_path}")

    if superset_rows:
        sup = pd.DataFrame(superset_rows).drop_duplicates(subset=["Title"])
        sup_path = OUT_DIR / "Superset_NoRows.xlsx"
        sup.to_excel(sup_path, index=False)
        print(f"\nSuperset: {len(sup)} rows → {sup_path}")


if __name__ == "__main__":
    main()
