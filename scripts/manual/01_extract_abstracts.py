import re
import html
import time
import requests
import pandas as pd
from pathlib import Path

INPUT_FILE   = "data/Gold_Standard.xlsx"
OUTPUT_FILE  = "data/Abstracts_Master.xlsx"
CACHE_FILE   = "data/abstracts_raw_cache.csv"
EMAIL        = "researcher@example.com"
PUBMED_DELAY = 0.34
DOI_DELAY    = 0.6
TIMEOUT      = 18
CACHE_EVERY  = 50

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

JUNK_PHRASES = [
    "access denied", "login required", "subscribe to read",
    "purchase this article", "sign in", "cookie", "javascript",
]

RE_MEDLINE_AB = re.compile(r'\nAB\s+-\s+(.+?)(?=\n[A-Z]{2,4}\s+-|\Z)', re.DOTALL)
RE_XML_ABST   = re.compile(r'<AbstractText(?:[^>]*)>(.*?)</AbstractText>', re.DOTALL | re.IGNORECASE)
RE_TAGS       = re.compile(r'<[^>]+>')


def clean(text):
    return " ".join(RE_TAGS.sub(" ", html.unescape(text)).split()).strip()


def is_valid(text):
    if not text or len(text) < 80:
        return False
    tl = text.lower()
    return not any(p in tl for p in JUNK_PHRASES)


def norm_doi(doi):
    if pd.isna(doi):
        return None
    doi = str(doi).strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi.org/"):
        if doi.lower().startswith(prefix):
            doi = doi[len(prefix):]
    return doi.strip() or None


def fetch_pubmed_medline(pmid):
    try:
        r = requests.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            params={"db": "pubmed", "id": pmid, "rettype": "medline", "retmode": "text"},
            headers=HEADERS, timeout=TIMEOUT,
        )
        r.raise_for_status()
        m = RE_MEDLINE_AB.search(r.text) or RE_XML_ABST.search(r.text)
        if m:
            return clean(m.group(1))
    except Exception:
        pass
    return None


def pubmed_pmid_from_doi(doi):
    try:
        r = requests.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            params={"db": "pubmed", "term": f"{doi}[doi]", "retmode": "json"},
            headers=HEADERS, timeout=TIMEOUT,
        )
        r.raise_for_status()
        ids = r.json().get("esearchresult", {}).get("idlist", [])
        return ids[0] if ids else None
    except Exception:
        return None


def fetch_doi_html(doi):
    patterns = [
        re.compile(r'<(?:div|section)[^>]+class="[^"]*abstract[^"]*"[^>]*>(.*?)</(?:div|section)>', re.DOTALL | re.IGNORECASE),
        re.compile(r'<(?:p|div)[^>]+id="[^"]*abstract[^"]*"[^>]*>(.*?)</(?:p|div)>', re.DOTALL | re.IGNORECASE),
        re.compile(r'<h2[^>]*>Abstract</h2>\s*<p[^>]*>(.*?)</p>', re.DOTALL | re.IGNORECASE),
        re.compile(r'<meta\s+name="description"\s+content="([^"]{80,})"', re.IGNORECASE),
        re.compile(r'class="c-article-section__content"[^>]*>(.*?)</div>', re.DOTALL | re.IGNORECASE),
        re.compile(r'class="article-section__content"[^>]*>(.*?)</div>', re.DOTALL | re.IGNORECASE),
        re.compile(r'class="abstract\s+author"[^>]*>(.*?)</div>', re.DOTALL | re.IGNORECASE),
    ]
    try:
        r = requests.get(f"https://doi.org/{doi}", headers=HEADERS,
                         timeout=TIMEOUT, allow_redirects=True)
        r.raise_for_status()
        for pat in patterns:
            m = pat.search(r.text)
            if m:
                text = clean(m.group(1))
                if is_valid(text):
                    return text
        jl = re.search(r'"abstract"\s*:\s*"([^"]{80,})"', r.text)
        if jl:
            return clean(jl.group(1))
    except Exception:
        pass
    return None


def fetch_europepmc(pmid=None, doi=None, title=None):
    query = pmid or (f'DOI:"{doi}"' if doi else f'TITLE:"{title}"')
    try:
        r = requests.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            params={"query": query, "format": "json", "resultType": "core"},
            headers=HEADERS, timeout=TIMEOUT,
        )
        r.raise_for_status()
        for item in r.json().get("resultList", {}).get("result", []):
            t = clean(item.get("abstractText", ""))
            if is_valid(t):
                return t
    except Exception:
        pass
    return None


def fetch_semantic_scholar(doi=None, title=None):
    try:
        r = requests.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params={"query": doi or title, "fields": "abstract"},
            headers=HEADERS, timeout=TIMEOUT,
        )
        r.raise_for_status()
        for item in r.json().get("data", []):
            t = clean(item.get("abstract", ""))
            if is_valid(t):
                return t
    except Exception:
        pass
    return None


def fetch_crossref(doi):
    try:
        r = requests.get(f"https://api.crossref.org/works/{doi}",
                         headers=HEADERS, timeout=TIMEOUT)
        r.raise_for_status()
        abst = r.json().get("message", {}).get("abstract", "")
        if abst:
            return clean(abst)
    except Exception:
        pass
    return None


def fetch_abstract(pmid, doi, title):
    doi  = norm_doi(doi)
    pmid = str(pmid).strip().replace(".0", "") if pd.notna(pmid) else None

    if pmid:
        a = fetch_pubmed_medline(pmid)
        time.sleep(PUBMED_DELAY)
        if a and is_valid(a):
            return a, "PubMed-PMID"

    if doi:
        pmid2 = pubmed_pmid_from_doi(doi)
        time.sleep(PUBMED_DELAY)
        if pmid2:
            a = fetch_pubmed_medline(pmid2)
            time.sleep(PUBMED_DELAY)
            if a and is_valid(a):
                return a, "PubMed-DOI"
        a = fetch_doi_html(doi)
        time.sleep(DOI_DELAY)
        if a:
            return a, "DOI-HTML"

    a = fetch_europepmc(pmid=pmid, doi=doi, title=title)
    time.sleep(DOI_DELAY)
    if a:
        return a, "EuropePMC"

    if doi or title:
        a = fetch_semantic_scholar(doi=doi, title=str(title) if pd.notna(title) else None)
        time.sleep(DOI_DELAY)
        if a:
            return a, "SemanticScholar"

    if doi:
        a = fetch_crossref(doi)
        time.sleep(DOI_DELAY)
        if a:
            return a, "CrossRef"

    return None, "NOT_FOUND"


def main():
    df = pd.read_excel(INPUT_FILE, sheet_name="1 Master")
    cache_path = Path(CACHE_FILE)
    if cache_path.exists():
        cache = pd.read_csv(cache_path).set_index("Index")
    else:
        cache = pd.DataFrame(columns=["Index", "Abstract", "Source"]).set_index("Index")

    rows = []
    for i, row in df.iterrows():
        if i in cache.index:
            rows.append({"Index": i, "PMID": row.get("PMID"), "DOI": row.get("DOI"),
                         "Title": row.get("Title"), "Abstract": cache.at[i, "Abstract"],
                         "Source": cache.at[i, "Source"]})
            continue

        abst, source = fetch_abstract(row.get("PMID"), row.get("DOI"), row.get("Title"))
        rows.append({"Index": i, "PMID": row.get("PMID"), "DOI": row.get("DOI"),
                     "Title": row.get("Title"), "Abstract": abst, "Source": source})
        cache.loc[i] = {"Abstract": abst, "Source": source}

        if (i + 1) % CACHE_EVERY == 0:
            cache.reset_index().to_csv(cache_path, index=False)

        print(f"[{i+1}/{len(df)}] {'OK' if abst else 'MISS'} ({source}) {str(row.get('Title',''))[:60]}")

    cache.reset_index().to_csv(cache_path, index=False)
    out_df = pd.DataFrame(rows)
    out_df = out_df[out_df["Abstract"].notna()].reset_index(drop=True)
    out_df.to_excel(OUTPUT_FILE, index=False)
    print(f"\n{len(out_df)} abstracts saved → {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
