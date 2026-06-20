# Systematic Review Pipeline — Neonatal Mortality in India

Automated multi-stage systematic literature review screening pipeline comparing four large language models (GPT-5.0, Gemini-3.0, Sonnet-4.5, Mistral-Med-3) against a human-curated gold standard. Focuses on studies reporting neonatal deaths within the first 28 days of life in India.

## Eligibility Criteria

Studies are included if they report neonatal deaths (deaths within 28 days of life among liveborn infants) in India and report at least one of: timing distribution of neonatal deaths, cause-specific neonatal mortality, or cause distribution across Day 1–7 and Day 8–28. Both community-based and facility-based observational studies (cross-sectional, cohort, prevalence) published up to 1 April 2025 are eligible, with no language restriction.

Studies are excluded if not conducted in India or reporting only pooled multi-country data; if the publication type is a review, meta-analysis, editorial, commentary, case report, case series, or expert opinion; if the study population consists entirely of neonates with a single specific condition; if the study covers only stillbirths or perinatal deaths without separate neonatal estimates; or if none of the three specified outcome constructs is reported.

## Pipeline

```
Stage 1  Deduplication          PubMed + Scopus + ProQuest → 3,597 unique records
Stage 2  Title Screening        LLM include/exclude on title alone → 644 retained
Stage 3  Abstract Screening     LLM screening with retrieved abstract → 76 retained (Gold B)
Fallback PDF OCR                PyMuPDF / Tesseract for unresolved abstracts
```

Identifier matching across all stages uses a priority cascade: PMID → DOI → normalised title string.

Abstract retrieval uses a sequential waterfall: PubMed E-utilities (PMID) → PubMed via DOI cross-reference → DOI resolver HTML parsing → Europe PMC → Semantic Scholar → CrossRef → Unpaywall OA PDF.

LLM calls use a base inter-request delay of 2 seconds, exponential backoff (60 s × 2^attempt) on HTTP 429, and linear backoff (10 s × attempt) on HTTP 5xx. Progress is checkpointed every 10 records.

Performance is measured per stage using Sensitivity, Specificity, PPV, and NPV against the stage-specific gold standard. A combined union model (include if any LLM includes) is also computed, prioritising sensitivity consistent with systematic review practice.

## Repository Structure

```
data/
  Gold_Standard.xlsx                       Master input (Title + Abstract screening sheets)
  Arbitrator Abstract Screening sheet_NG.xlsx   Gold Standard B (76 papers)
  llm_outputs/
    stage2/   {Model}_Stage2.xlsx          LLM title screening outputs
    stage3/   {Model}_Stage3.xlsx          LLM abstract screening outputs

scripts/
  manual/
    01_extract_abstracts.py               Waterfall abstract retrieval (7 sources)
    02_filter_gold_standard.py            Retain records with retrieved abstracts
    03_compare_stage2.py                  Annotate LLM outputs vs gold; build superset
    04_stage2_metrics.py                  Stage 2 confusion matrix metrics
    05_fetch_abstracts_superset.py        Abstract retrieval for superset papers
    06_pdf_ocr_pipeline.py               PDF download + PyMuPDF / Tesseract OCR
    07_stage3_metrics_goldA.py            Stage 3 metrics vs Gold A (32 papers)
    08_stage3_metrics_goldB_ng.py         Stage 3 metrics vs Gold B / NG (76 papers)
  llm/
    stage2_title_screening.py             Title screening via all 4 LLM APIs
    stage3_abstract_screening.py          Abstract screening via all 4 LLM APIs
    stage3_combined_verify.py             Union-rule combined verification
    generate_figure.py                    Reproduce results/figures/

results/
  stage2/   AllLLMs_Stage2_Metrics.csv
  stage3/   AllLLMs_Stage3_Metrics_GoldA.csv
            AllLLMs_Stage3_Metrics_GoldB_NG.csv
  figures/  paper_filtering_comparison.png
```

## Usage

```bash
pip install -r requirements.txt
sudo apt-get install tesseract-ocr

python scripts/manual/01_extract_abstracts.py
python scripts/manual/02_filter_gold_standard.py
python scripts/llm/stage2_title_screening.py
python scripts/manual/04_stage2_metrics.py
python scripts/llm/stage3_abstract_screening.py
python scripts/manual/07_stage3_metrics_goldA.py
python scripts/manual/08_stage3_metrics_goldB_ng.py
python scripts/llm/generate_figure.py
```

## Results — Stage 2 (Title Screening, Gold Standard: 644 of 3,597)

| Model            | Sensitivity | Specificity | PPV   | NPV   |
|------------------|-------------|-------------|-------|-------|
| GPT-5.0          | 0.129       | 0.984       | 0.634 | 0.838 |
| Gemini-3.0       | 0.526       | 0.453       | 0.173 | 0.814 |
| Sonnet-4.5       | 0.916       | 0.203       | 0.200 | 0.917 |
| Mistral-Med-3    | 0.568       | 0.544       | 0.214 | 0.853 |
| Combined (All 4) | 0.935       | 0.131       | 0.190 | 0.902 |

## Results — Stage 3 (Abstract Screening, Gold B = 76 of 644)

| Model            | Sensitivity | Specificity | PPV   | NPV   |
|------------------|-------------|-------------|-------|-------|
| GPT-5.0          | 0.092       | 0.986       | 0.467 | 0.890 |
| Gemini-3.0       | 0.250       | 0.861       | 0.194 | 0.896 |
| Sonnet-4.5       | 0.303       | 0.917       | 0.329 | 0.908 |
| Mistral-Med-3    | 0.000       | 0.988       | 0.000 | 0.881 |
| Combined (All 4) | 0.395       | 0.794       | 0.204 | 0.907 |
