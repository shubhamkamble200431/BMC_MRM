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

INPUT_FILE  = "data/Gold_Standard.xlsx"
OUT_DIR     = Path("data/llm_outputs/stage2")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DELAY       = 2.0
MAX_RETRIES = 6
RETRY_BASE  = 60
CHECKPOINT  = 10

SYSTEM_PROMPT = (
    "You are a systematic review assistant screening titles of research papers "
    "for a review of neonatal mortality in India. Apply the eligibility criteria "
    "strictly based on the title text alone."
)

CRITERIA_BLOCK = """
Eligibility framework (Population-Concept-Context):

INCLUDE if the title suggests:
  - Population: neonates (deaths within first 28 days of life among liveborn infants) in India
  - Concept: reports on timing of neonatal deaths, causes of neonatal deaths, or distribution
    of causes across early (Day 1-7) or late (Day 8-28) neonatal period
  - Context: India-specific study (single-centre, multi-centre, community-based or facility-based)
  - Design: original observational study (cross-sectional, cohort, or prevalence)

EXCLUDE if the title suggests:
  - Study not conducted in India, or reports only multi-country pooled data without India-specific estimates
  - Publication type is a review, meta-analysis, editorial, commentary, expert opinion,
    case report, case series, perspective, or newspaper report
  - Study population restricted entirely to neonates with a single specific disease or complication
    (e.g., only respiratory distress, only tetanus, only neonatal sepsis)
  - Study addresses only stillbirths, or reports perinatal deaths without separate neonatal estimates
  - Study outcome does not include neonatal deaths within 28 days of life

OUTPUT FORMAT (strict):
Decision: INCLUDE / EXCLUDE
Reason: [one sentence]
"""


def build_prompt(title):
    return f"{CRITERIA_BLOCK}\nTitle: \"{title}\"\n\nClassify this title."


def parse_decision(text):
    return "Yes" if re.search(r"\bINCLUDE\b", text, re.IGNORECASE) else "No"


def call_openai(title):
    r = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {API_KEYS['GPT-5.0']}", "Content-Type": "application/json"},
        json={"model": MODELS["GPT-5.0"], "temperature": 0, "max_tokens": 150,
              "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                           {"role": "user",   "content": build_prompt(title)}]},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def call_gemini(title):
    r = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODELS['Gemini-3.0']}:generateContent",
        params={"key": API_KEYS["Gemini-3.0"]},
        json={"contents": [{"parts": [{"text": f"{SYSTEM_PROMPT}\n\n{build_prompt(title)}"}]}]},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]


def call_anthropic(title):
    r = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": API_KEYS["Sonnet-4.5"], "anthropic-version": "2023-06-01",
                 "Content-Type": "application/json"},
        json={"model": MODELS["Sonnet-4.5"], "max_tokens": 150,
              "system": SYSTEM_PROMPT,
              "messages": [{"role": "user", "content": build_prompt(title)}]},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["content"][0]["text"]


def call_mistral(title):
    r = requests.post(
        "https://api.mistral.ai/v1/chat/completions",
        headers={"Authorization": f"Bearer {API_KEYS['Mistral-Med-3']}", "Content-Type": "application/json"},
        json={"model": MODELS["Mistral-Med-3"], "temperature": 0, "max_tokens": 150,
              "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                           {"role": "user",   "content": build_prompt(title)}]},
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


def call_with_retry(model_name, title):
    for attempt in range(MAX_RETRIES):
        try:
            response = CALLERS[model_name](title)
            return parse_decision(response), response
        except requests.HTTPError as e:
            code = e.response.status_code
            wait = RETRY_BASE * (2 ** attempt) if code == 429 else 10 * (attempt + 1)
            print(f"    HTTP {code} (attempt {attempt+1}) — sleeping {wait}s")
            time.sleep(wait)
        except Exception as e:
            return "ERROR", str(e)
    return "ERROR", "Max retries exceeded"


def main():
    df = pd.read_excel(INPUT_FILE, sheet_name="Title screening")
    print(f"Loaded {len(df)} records for Stage 2 title screening")

    for model_name in MODELS:
        print(f"\n{'='*55}\n  {model_name}\n{'='*55}")
        out_path = OUT_DIR / f"{model_name}_Stage2.xlsx"

        if out_path.exists():
            done = pd.read_excel(out_path)
        else:
            done = df.copy()
            done["LLM_Decision"] = None
            done["LLM_Response"] = None

        for i, row in df.iterrows():
            if i < len(done) and pd.notna(done.at[i, "LLM_Decision"]):
                continue
            title = str(row.get("Title", "")).strip()
            if not title:
                done.at[i, "LLM_Decision"] = "No"
                done.at[i, "LLM_Response"] = "empty title"
                continue

            decision, response = call_with_retry(model_name, title)
            done.at[i, "LLM_Decision"] = decision
            done.at[i, "LLM_Response"] = response

            if (i + 1) % CHECKPOINT == 0:
                done.to_excel(out_path, index=False)

            time.sleep(DELAY)

        included = (done["LLM_Decision"] == "Yes").sum()
        done.to_excel(out_path, index=False)
        print(f"  {included}/{len(df)} included → {out_path}")


if __name__ == "__main__":
    main()
