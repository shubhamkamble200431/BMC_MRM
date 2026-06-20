import pandas as pd
from pathlib import Path

INPUT_GOLD  = "data/Gold_Standard.xlsx"
CACHE_FILE  = "data/abstracts_raw_cache.csv"
OUTPUT_FILE = "data/Filtered_Gold_Standard.xlsx"


def norm_id(val):
    if pd.isna(val):
        return None
    s = str(val).strip().lower().replace(".0", "")
    for pfx in ("https://doi.org/", "http://doi.org/", "doi.org/"):
        if s.startswith(pfx):
            s = s[len(pfx):]
    return s.strip() or None


def main():
    ts  = pd.read_excel(INPUT_GOLD, sheet_name="Title screening")
    inc = ts[ts["Arbitrator_decision"].str.strip().str.lower() == "selected for ar"].copy()
    print(f"Records entering Stage 3: {len(inc)}")

    cache = pd.read_csv(CACHE_FILE)
    cache = cache[cache["Abstract"].notna() &
                  (cache["Abstract"].astype(str).str.strip() != "")].copy()

    by_pmid = {norm_id(r["PMID"]): r["Abstract"]
               for _, r in cache.iterrows() if norm_id(r.get("PMID"))}
    by_doi  = {norm_id(r["DOI"]):  r["Abstract"]
               for _, r in cache.iterrows() if norm_id(r.get("DOI"))}

    def get_abstract(row):
        pmid = norm_id(row.get("PMID"))
        doi  = norm_id(row.get("DOI"))
        if pmid and pmid in by_pmid:
            return by_pmid[pmid]
        if doi and doi in by_doi:
            return by_doi[doi]
        return None

    inc["Abstract"] = inc.apply(get_abstract, axis=1)
    filtered = inc[inc["Abstract"].notna()].reset_index(drop=True)
    print(f"Records with retrieved abstracts: {len(filtered)}")
    filtered.to_excel(OUTPUT_FILE, index=False)
    print(f"Saved → {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
