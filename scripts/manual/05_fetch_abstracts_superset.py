import re
import html
import time
import requests
import pandas as pd
from pathlib import Path

INPUT_FILE  = "results/stage2/Superset_NoRows.xlsx"
OUTPUT_FILE = "results/stage2/Superset_with_abstracts.xlsx"
CACHE_FILE  = "data/superset_abstracts_cache.csv"

PUBMED_DELAY = 0.34
DOI_DELAY    = 0.6
TIMEOUT      = 18

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; systematic-review-bot/1.0)",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

JUNK = ["access denied", "login required", "subscribe to read",
        "purchase this article", "sign in", "cookie", "javascript"]

RE_MEDLINE = re.compile(r'\nAB\s+-\s+(.+?)(?=\n[A-Z]{2,4}\s+-|\Z)', re.DOTALL)
RE_XML_AB  = re.compile(r'<AbstractText(?:[^>]*)>(.*?)</AbstractText>', re.DOTALL | re.IGNORECASE)
RE_TAGS    = re.compile(r'<[^>]+>')


def clean(t):
    return " ".join(RE_TAGS.sub(" ", html.unescape(t)).split()).strip()


def valid(t):
    return bool(t) and len(t) > 80 and not any(p in t.lower() for p in JUNK)


def norm_doi(doi):
    if pd.isna(doi):
        return None
    s = str(doi).strip()
    for pfx in ("https://doi.org/", "http://doi.org/"):
        if s.lower().startswith(pfx):
            s = s[len(pfx):]
    return s.strip() or None


def pubmed(pmid):
    try:
        r = requests.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            params={"db": "pubmed", "id": pmid, "rettype": "medline", "retmode": "text"},
            headers=HEADERS, timeout=TIMEOUT,
        )
        m = RE_MEDLINE.search(r.text) or RE_XML_AB.search(r.text)
        if m:
            return clean(m.group(1))
    except Exception:
        pass
    return None


def doi_html(doi):
    try:
        r = requests.get(f"https://doi.org/{doi}", headers=HEADERS, timeout=TIMEOUT)
        for pat in [
            re.compile(r'<(?:div|section)[^>]+class="[^"]*abstract[^"]*"[^>]*>(.*?)</(?:div|section)>', re.DOTALL | re.IGNORECASE),
            re.compile(r'<h2[^>]*>Abstract</h2>\s*<p[^>]*>(.*?)</p>', re.DOTALL | re.IGNORECASE),
        ]:
            m = pat.search(r.text)
            if m:
                t = clean(m.group(1))
                if valid(t):
                    return t
    except Exception:
        pass
    return None


def europepmc(pmid=None, doi=None):
    try:
        q = pmid or (f'DOI:"{doi}"' if doi else None)
        if not q:
            return None
        r = requests.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            params={"query": q, "format": "json", "resultType": "core"},
            headers=HEADERS, timeout=TIMEOUT,
        )
        for item in r.json().get("resultList", {}).get("result", []):
            t = clean(item.get("abstractText", ""))
            if valid(t):
                return t
    except Exception:
        pass
    return None


def waterfall(pmid, doi):
    if pmid:
        a = pubmed(pmid)
        time.sleep(PUBMED_DELAY)
        if a and valid(a):
            return a, "PubMed"
    if doi:
        a = doi_html(doi)
        time.sleep(DOI_DELAY)
        if a:
            return a, "DOI-HTML"
    a = europepmc(pmid=pmid, doi=doi)
    time.sleep(DOI_DELAY)
    if a:
        return a, "EuropePMC"
    return None, "NOT_FOUND"


def main():
    df = pd.read_excel(INPUT_FILE)
    cache_path = Path(CACHE_FILE)
    if cache_path.exists():
        cache = pd.read_csv(cache_path).set_index("_idx")
    else:
        cache = pd.DataFrame(columns=["_idx", "Abstract", "Source"]).set_index("_idx")

    for i, row in df.iterrows():
        if i in cache.index:
            df.at[i, "Abstract"] = cache.at[i, "Abstract"]
            df.at[i, "Source"]   = cache.at[i, "Source"]
            continue
        pmid = str(row.get("PMID", "")).strip().replace(".0", "") or None
        doi  = norm_doi(row.get("DOI"))
        a, src = waterfall(pmid, doi)
        df.at[i, "Abstract"] = a
        df.at[i, "Source"]   = src
        cache.loc[i] = {"Abstract": a, "Source": src}
        if (i + 1) % 20 == 0:
            cache.reset_index().rename(columns={"index": "_idx"}).to_csv(cache_path, index=False)
        print(f"[{i+1}/{len(df)}] {'OK' if a else 'MISS'} ({src}) {str(row.get('Title',''))[:60]}")

    cache.reset_index().rename(columns={"index": "_idx"}).to_csv(cache_path, index=False)
    df.to_excel(OUTPUT_FILE, index=False)
    print(f"\n{df['Abstract'].notna().sum()}/{len(df)} found → {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
