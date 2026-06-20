import re
import time
import requests
import pandas as pd
from pathlib import Path

API_KEYS = {
    "GPT-5.0":       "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",
    "Gemini-3.0":    "AIzaSyBNDjyP_-DrqBVo96ywXEJEib1nLWwUyys",
    "Sonnet-4.5":    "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",
    "Mistral-Med-3": "yzX5pmqLfUUhdUrygtmvPbLwMABNxdOg",
}

MODELS = {
    "GPT-5.0":       "gpt-5.0",
    "Gemini-3.0":    "gemini-3.0",
    "Sonnet-4.5":    "claude-sonnet-4-5",
    "Mistral-Med-3": "mistral-med-3",
}

INPUT_FILE  = "data/Filtered_Gold_Standard.xlsx"
OUT_DIR     = Path("data/llm_outputs/stage3")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DELAY       = 2.0
MAX_RETRIES = 6
RETRY_BASE  = 60
CHECKPOINT  = 10

SYSTEM_PROMPT = (
    "You are a systematic review assistant screening abstracts of research papers "
    "for a review of neonatal mortality in India. Apply the eligibility criteria "
    "precisely. Where an abstract is unavailable, screen on title alone and note this."
)

CRITERIA_BLOCK = """
Eligibility framework (Population-Concept-Context):

INCLUDE if ALL of the following are satisfied:
  Population : Study describes liveborn neonates in India with deaths within the first
               28 days of life, regardless of birth or death setting (community or facility).
  Concept    : Study reports at least ONE of: (a) timing distribution of neonatal deaths
               within the neonatal period, (b) cause-specific neonatal mortality,
               (c) distribution of causes across Day 1-7 and Day 8-28. Data must be
               granular enough to extract proportional estimates. Aggregate neonatal
               mortality rates alone are insufficient.
  Context    : Study is India-specific. Multi-country studies are eligible only if
               India-specific estimates are reported separately.
  Design     : Original observational study (cross-sectional, cohort, prevalence).
               Published up to 1 April 2025. No language restriction.

EXCLUDE if ANY of the following apply:
  - Study not conducted in India, or reports only pooled multi-country data
  - Publication type: review, meta-analysis, editorial, commentary, expert opinion,
    case report, case series, perspective piece, or newspaper report
  - Study population consists entirely of neonates with a single specific condition
    (e.g., only respiratory distress syndrome, only tetanus, only sepsis, only jaundice)
    because such studies cannot yield a cause distribution representative of all neonatal deaths
  - Study addresses only stillbirths, or reports perinatal deaths without separate
    neonatal (first 28-day) estimates
  - Study does not report any of the three specified outcome constructs

OUTPUT FORMAT (strict):
Decision: selected / not selected
Reason: [one sentence citing the specific criterion]
"""


def build_prompt(title, abstract):
    text = f"Title: {title}\n"
    if abstract and str(abstract).strip():
        text += f"Abstract: {abstract}\n"
    else:
        text += "(Abstract unavailable — screen on title alone)\n"
    text += f"\n{CRITERIA_BLOCK}"
    return text


def parse_decision(text):
    return "selected" if re.search(r"\bselected\b", text, re.IGNORECASE) else "not selected"


def call_openai(title, abstract):
    r = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {API_KEYS['GPT-5.0']}", "Content-Type": "application/json"},
        json={"model": MODELS["GPT-5.0"], "temperature": 0, "max_tokens": 200,
              "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                           {"role": "user",   "content": build_prompt(title, abstract)}]},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def call_gemini(title, abstract):
    r = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODELS['Gemini-3.0']}:generateContent",
        params={"key": API_KEYS["Gemini-3.0"]},
        json={"contents": [{"parts": [{"text": f"{SYSTEM_PROMPT}\n\n{build_prompt(title, abstract)}"}]}]},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]


def call_anthropic(title, abstract):
    r = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": API_KEYS["Sonnet-4.5"], "anthropic-version": "2023-06-01",
                 "Content-Type": "application/json"},
        json={"model": MODELS["Sonnet-4.5"], "max_tokens": 200,
              "system": SYSTEM_PROMPT,
              "messages": [{"role": "user", "content": build_prompt(title, abstract)}]},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["content"][0]["text"]


def call_mistral(title, abstract):
    r = requests.post(
        "https://api.mistral.ai/v1/chat/completions",
        headers={"Authorization": f"Bearer {API_KEYS['Mistral-Med-3']}", "Content-Type": "application/json"},
        json={"model": MODELS["Mistral-Med-3"], "temperature": 0, "max_tokens": 200,
              "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                           {"role": "user",   "content": build_prompt(title, abstract)}]},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


CALLERS = {
    "GPT-5.0":       call_openai,
    "Gemini-3.0":    call_gemini,
    "Sonnet-4.5":    call_anthropic,
    "Mistral-Med-3": call_mistral,
}


def call_with_retry(model_name, title, abstract):
    for attempt in range(MAX_RETRIES):
        try:
            response = CALLERS[model_name](title, abstract)
            return parse_decision(response), response
        except requests.HTTPError as e:
            code = e.response.status_code
            wait = RETRY_BASE * (2 ** attempt) if code == 429 else 10 * (attempt + 1)
            print(f"    HTTP {code} (attempt {attempt+1}) — sleeping {wait}s")
            time.sleep(wait)
        except Exception as e:
            return "error", str(e)
    return "error", "Max retries exceeded"


def main():
    df = pd.read_excel(INPUT_FILE)
    print(f"Loaded {len(df)} records for Stage 3 abstract screening")

    for model_name in MODELS:
        print(f"\n{'='*55}\n  {model_name}\n{'='*55}")
        out_path = OUT_DIR / f"{model_name}_Stage3.xlsx"

        if out_path.exists():
            done = pd.read_excel(out_path)
        else:
            done = df.copy()
            done["LLM_Decision"] = None
            done["LLM_Response"] = None

        for i, row in df.iterrows():
            if i < len(done) and pd.notna(done.at[i, "LLM_Decision"]):
                continue
            title    = str(row.get("Title", "")).strip()
            abstract = row.get("Abstract")
            abstract = str(abstract).strip() if pd.notna(abstract) else None

            decision, response = call_with_retry(model_name, title, abstract)
            done.at[i, "LLM_Decision"] = decision
            done.at[i, "LLM_Response"] = response

            if (i + 1) % CHECKPOINT == 0:
                done.to_excel(out_path, index=False)

            time.sleep(DELAY)

        selected = (done["LLM_Decision"] == "selected").sum()
        done.to_excel(out_path, index=False)
        print(f"  {selected}/{len(df)} selected → {out_path}")


if __name__ == "__main__":
    main()
