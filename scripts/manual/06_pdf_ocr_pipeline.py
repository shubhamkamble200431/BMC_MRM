import re
import time
import requests
import pandas as pd
from pathlib import Path

INPUT_FILE  = "results/stage2/Superset_with_abstracts.xlsx"
OUTPUT_FILE = "results/stage2/Superset_with_ocr_abstracts.xlsx"
PDF_DIR     = Path("data/downloaded_pdfs")
PDF_DIR.mkdir(parents=True, exist_ok=True)

EMAIL   = "researcher@example.com"
TIMEOUT = 25
MAX_PDF = 50 * 1024 * 1024

SCIHUB_MIRRORS = [
    "https://sci-hub.se", "https://sci-hub.st", "https://sci-hub.ru",
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; pdf-fetcher/1.0)",
    "Accept": "application/pdf,text/html,*/*;q=0.8",
}

RE_ABSTRACT_HDR = re.compile(r'\bABSTRACT\b', re.IGNORECASE)
SECTION_BREAK   = re.compile(r'\b(Introduction|Background|Methods|Keywords|Objectives)\b', re.IGNORECASE)


def unpaywall_pdf_url(doi):
    try:
        r = requests.get(f"https://api.unpaywall.org/v2/{doi}",
                         params={"email": EMAIL}, timeout=15)
        best = r.json().get("best_oa_location") or {}
        return best.get("url_for_pdf")
    except Exception:
        return None


def scihub_pdf_url(identifier):
    for mirror in SCIHUB_MIRRORS:
        try:
            r = requests.get(f"{mirror}/{identifier}", headers=HEADERS, timeout=15)
            for pat in [
                re.compile(r'<iframe[^>]+src="([^"]+\.pdf[^"]*)"', re.IGNORECASE),
                re.compile(r'<embed[^>]+src="([^"]+\.pdf[^"]*)"', re.IGNORECASE),
                re.compile(r'href="([^"]+\.pdf[^"]*)"', re.IGNORECASE),
            ]:
                m = pat.search(r.text)
                if m:
                    url = m.group(1)
                    return ("https:" + url) if url.startswith("//") else url
        except Exception:
            continue
    return None


def find_pdf_url(pmid=None, doi=None):
    if doi:
        url = unpaywall_pdf_url(doi)
        if url:
            return url, "Unpaywall"
        url = scihub_pdf_url(doi)
        if url:
            return url, "Sci-Hub-DOI"
    if pmid:
        try:
            r = requests.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/elink.fcgi",
                params={"dbfrom": "pubmed", "db": "pmc", "id": pmid, "retmode": "json"},
                timeout=12,
            )
            links = r.json().get("linksets", [{}])[0].get("linksetdbs", [{}])[0].get("links", [])
            if links:
                return f"https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{links[0]}/pdf/", "PMC"
        except Exception:
            pass
        url = scihub_pdf_url(pmid)
        if url:
            return url, "Sci-Hub-PMID"
    return None, "NO_URL"


def download_pdf(url):
    try:
        r = requests.get(url, headers=HEADERS, timeout=TIMEOUT, stream=True)
        r.raise_for_status()
        chunks, total = [], 0
        for chunk in r.iter_content(8192):
            chunks.append(chunk)
            total += len(chunk)
            if total > MAX_PDF:
                return None
        data = b"".join(chunks)
        return data if data[:4] == b"%PDF" else None
    except Exception:
        return None


def extract_abstract_from_pdf(pdf_bytes):
    try:
        import fitz
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        text = "\n".join(page.get_text() for page in doc)
    except Exception:
        text = _ocr_pdf(pdf_bytes)

    if not text:
        return None
    m = RE_ABSTRACT_HDR.search(text)
    if not m:
        return None
    after  = text[m.end():]
    sb     = SECTION_BREAK.search(after)
    snippet = after[:sb.start()] if sb else after[:1500]
    result = " ".join(snippet.split()).strip()
    return result if len(result) > 80 else None


def _ocr_pdf(pdf_bytes):
    try:
        import fitz
        import pytesseract
        from PIL import Image
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        pages = []
        for page in doc:
            pix = page.get_pixmap(dpi=300)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            pages.append(pytesseract.image_to_string(img, lang="eng"))
        return "\n".join(pages)
    except Exception:
        return None


def main():
    df = pd.read_excel(INPUT_FILE)
    missing = df[df["Abstract"].isna() | (df["Abstract"].astype(str).str.strip() == "")].copy()
    print(f"Missing abstracts: {len(missing)}")

    for i, row in missing.iterrows():
        pmid = str(row.get("PMID", "")).strip().replace(".0", "") or None
        doi  = str(row.get("DOI", "")).strip() or None

        pdf_url, src = find_pdf_url(pmid=pmid, doi=doi)
        if not pdf_url:
            df.at[i, "PDF_Status"] = "NO_URL"
            continue

        pdf_bytes = download_pdf(pdf_url)
        if not pdf_bytes:
            df.at[i, "PDF_Status"] = "DOWNLOAD_FAILED"
            df.at[i, "PDF_Source"] = src
            df.at[i, "PDF_URL"]    = pdf_url
            continue

        abstract = extract_abstract_from_pdf(pdf_bytes)
        if abstract:
            df.at[i, "Abstract"]   = abstract
            df.at[i, "PDF_Status"] = "OK"
            df.at[i, "PDF_Source"] = src
            df.at[i, "PDF_URL"]    = pdf_url
            print(f"  [{i}] OK ({src}) — {len(abstract)} chars")
        else:
            df.at[i, "PDF_Status"] = "EXTRACT_FAILED"
            df.at[i, "PDF_Source"] = src

        time.sleep(1.0)

    df.to_excel(OUTPUT_FILE, index=False)
    ok = (df.get("PDF_Status") == "OK").sum()
    print(f"\nOCR OK: {ok}/{len(missing)} → {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
