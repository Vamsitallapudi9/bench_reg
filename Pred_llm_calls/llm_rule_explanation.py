import pandas as pd
import json
import time
import re
import os
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from anthropic import AnthropicVertex
from google import genai
from google.genai import types


# ─── CONFIG ─────────────────────────────────────────────────────

LOCATION = "us-east5"
PROJECT_ID = "prj-studycentral-b06ec571-dev"

MAX_WORKERS = 15
MAX_RETRIES = 5

PROVIDER = "claude-sonnet-4.5"
# PROVIDER = "claude-opus-4.5"
# PROVIDER = "gemini-3.1-pro"
# PROVIDER = "gemini-2.5-pro"

MODEL_REGISTRY = {
    "claude-sonnet-4.5": "claude-sonnet-4-5@20250929",
    "claude-opus-4.5":   "claude-opus-4-5@20251101",
    "gemini-2.5-pro":    "gemini-2.5-pro",
    "gemini-3.1-pro":    "gemini-3.1-pro-preview",
}


# ─── CLIENTS ────────────────────────────────────────────────────

claude_client = AnthropicVertex(
    region=LOCATION,
    project_id=PROJECT_ID,
)

gemini_client = genai.Client(
    vertexai=True,
    project=PROJECT_ID,
    location="global",
)


# ─── RULES ──────────────────────────────────────────────────────

with open("/home/jupyter/Ridhima/benchmarking/rules_for_context/cfr_R2_R3.txt") as f:
    RULE_LIST = f.read()


PROMPT_TEMPLATE = """
You are a clinical compliance reviewer.

RULE LIST

{rules}

DEVIATION

{deviation}

TASK
Map the deviation to ALL applicable rules from the rule list (CFR and/or ICH).

SELECTION LOGIC

Evaluate BOTH CFR (21 CFR...) and ICH rules together.

Identify ALL rules that are directly or partially violated by the deviation.

Do NOT restrict selection to only one framework.

If multiple rules apply, include all relevant ones.

Prefer more specific rules over generic ones when overlap exists.

Do NOT include irrelevant or loosely related rules.

OUTPUT FORMAT

Return ONLY this raw JSON object and nothing else:

{{"llm_rule_citation": "...", "llm_explanation": "..."}}

FIELD DEFINITIONS

llm_rule_citation: Copy-paste the EXACT rule text from the rule list.
Format as: "regulation_number - description".

If multiple citations apply, separate with ", " (comma and space).

Example:
"21 CFR 312.32(c)(1)(i) - Sponsor shall notify FDA of any adverse experience associated with use of drug that is both serious and unexpected no later than 15 calendar days after initial receipt of information, ICH E2A Section 5.2 - Expedited reporting timeframes begin when the sponsor first receives the information"

Do NOT paraphrase. Do NOT modify wording.
Only cite rules that appear in the provided rule list.

llm_explanation:
Write a concise 2–3 line explanation clearly linking specific facts from the deviation to the selected rule(s).
Focus on why the deviation violates each cited rule.

STRICT CONSTRAINTS

JSON keys MUST be exactly "llm_rule_citation" and "llm_explanation".

Do NOT add extra keys.

Do NOT wrap in markdown or backticks.

Do NOT include any text before or after the JSON.

Output must be a single valid JSON object.
"""


PROMPT_TEMPLATE_NO_CONTEXT = """


You are a clinical compliance reviewer with expert knowledge of FDA regulations.

DEVIATION
---------
{deviation}

TASK
Based on your knowledge of the following FDA CFR regulations, identify the single most applicable rule that this deviation violates:
- 21 CFR Part 50 (Protection of Human Subjects)
- 21 CFR Part 54 (Financial Disclosure by Clinical Investigators)
- 21 CFR Part 56 (Institutional Review Boards)
- 21 CFR Part 11 (Electronic Records; Electronic Signatures)
- 21 CFR Part 312 (Investigational New Drug Application)
- 21 CFR Part 314 (Applications for FDA Approval to Market a New Drug)

OUTPUT FORMAT
Return ONLY this raw JSON object and nothing else:

{{"llm_rule_citation": "...", "llm_explanation": "..."}}

FIELD DEFINITIONS
- llm_rule_citation: Provide the specific CFR citation followed by " - " (space-dash-space) and then the complete rule text from your knowledge of these regulations. Format as: "regulation_number - description". If multiple citations apply, separate with ", " (comma and space). Example: "21 CFR 312.57 - Recordkeeping and record retention - A sponsor shall maintain adequate records showing receipt, shipment, or other disposition of the investigational drug, ICH E6(R2) Section 5.14.3 - Investigational product(s) should be stored as specified by the sponsor".
- llm_explanation: Write a concise explanation in 2–3 lines stating which specific fact in the deviation violates the rule and why.

STRICT CONSTRAINTS
- The JSON keys MUST be exactly "llm_rule_citation" and "llm_explanation".
- Do NOT use any other key names.
- Do NOT wrap the JSON in markdown code fences.
- Do NOT include backticks.
- Do NOT include commentary or text before or after the JSON.
- Output must be a single valid JSON object.
- Only cite rules from the six CFR parts listed above.

"""


# ─── MODEL RESOLUTION ───────────────────────────────────────────

def _resolve_model(provider):
    return MODEL_REGISTRY[provider]


def _is_claude(provider):
    return provider.startswith("claude")


# ─── PROVIDER CALLERS ───────────────────────────────────────────

def _call_claude(prompt, model_id):

    response_text = ""

    with claude_client.messages.stream(
        model=model_id,
        max_tokens=10240,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:

        for text in stream.text_stream:
            response_text += text

        final = stream.get_final_message()

    return (
        response_text,
        final.usage.input_tokens,
        final.usage.output_tokens,
    )


def _call_gemini(prompt, model_id):

    response = gemini_client.models.generate_content(
        model=model_id,
        contents=[prompt],
        config=types.GenerateContentConfig(
            temperature=0,
            max_output_tokens=10240,
            response_mime_type="application/json",
        ),
    )

    input_tokens = getattr(response.usage_metadata, "prompt_token_count", 0) or 0
    output_tokens = getattr(response.usage_metadata, "candidates_token_count", 0) or 0

    return response.text, input_tokens, output_tokens


def _call_llm(prompt, provider=None):

    provider = provider or PROVIDER
    model_id = _resolve_model(provider)

    if _is_claude(provider):
        return _call_claude(prompt, model_id)
    else:
        return _call_gemini(prompt, model_id)


# ─── ROBUST JSON PARSER ─────────────────────────────────────────

def parse_llm_json(response_text):

    cleaned = response_text.strip()

    # remove markdown fences
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        cleaned = cleaned.rsplit("```", 1)[0]

    # extract json block
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)

    if not match:
        return None, cleaned

    json_text = match.group(0)

    try:
        parsed = json.loads(json_text)
    except Exception:
        return None, json_text

    # rule = parsed.get("rule_citation")
    # explanation = parsed.get("explanation")
    
    rule = parsed.get("llm_rule_citation") or parsed.get("rule_citation")
    explanation = parsed.get("llm_explanation") or parsed.get("explanation")

    # nested dict safety
    if isinstance(rule, dict):
        rule = rule.get("rule_citation")

    if isinstance(explanation, dict):
        explanation = explanation.get("explanation")

    # fallback recovery
    if (not rule or len(str(rule).strip()) < 10) and explanation:

        exp = str(explanation)

        if "|" in exp:
            parts = exp.split("\n", 1)

            if "|" in parts[0]:
                rule = parts[0].strip()
                explanation = parts[1].strip() if len(parts) > 1 else explanation

    if not rule:
        rule = "PARSE_ERROR"

    return rule, explanation


# ─── SINGLE DEVIATION ANALYSIS ──────────────────────────────────

def analyze_deviation(deviation, provider=None):

    prompt = PROMPT_TEMPLATE.format(
        rules=RULE_LIST,
        deviation=deviation,
    )

    for attempt in range(MAX_RETRIES):

        try:

            response_text, input_tokens, output_tokens = _call_llm(
                prompt,
                provider,
            )

            rule, explanation = parse_llm_json(response_text)

            return rule, explanation, input_tokens, output_tokens

        except Exception as e:

            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):

                wait = 2 ** attempt * 10
                print(f"Retrying in {wait}s")

                time.sleep(wait)

            else:

                return None, f"ERROR: {e}", 0, 0

    return None, "ERROR: Max retries exceeded", 0, 0


# ─── SINGLE DEVIATION ANALYSIS (NO CONTEXT) ─────────────────────

def analyze_deviation_no_context(deviation, provider=None):

    prompt = PROMPT_TEMPLATE_NO_CONTEXT.format(
        deviation=deviation,
    )

    for attempt in range(MAX_RETRIES):

        try:

            response_text, input_tokens, output_tokens = _call_llm(
                prompt,
                provider,
            )

            rule, explanation = parse_llm_json(response_text)

            return rule, explanation, input_tokens, output_tokens

        except Exception as e:

            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):

                wait = 2 ** attempt * 10
                print(f"Retrying in {wait}s")

                time.sleep(wait)

            else:

                return None, f"ERROR: {e}", 0, 0

    return None, "ERROR: Max retries exceeded", 0, 0


# ─── PARALLEL EXECUTION ─────────────────────────────────────────

def analyze_deviations_parallel(deviations, provider=None):

    results = [None] * len(deviations)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:

        futures = {
            executor.submit(analyze_deviation, dev, provider): i
            for i, dev in enumerate(deviations)
        }

        for future in tqdm(
            as_completed(futures),
            total=len(deviations),
            desc="Analyzing",
        ):

            idx = futures[future]

            try:
                results[idx] = future.result()
            except Exception as e:
                results[idx] = (None, f"ERROR: {e}", 0, 0)

    rule_list = [r[0] for r in results]
    reason_list = [r[1] for r in results]
    input_tokens_list = [r[2] for r in results]
    output_tokens_list = [r[3] for r in results]

    return rule_list, reason_list, input_tokens_list, output_tokens_list


def analyze_deviations_parallel_no_context(deviations, provider=None):

    results = [None] * len(deviations)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:

        futures = {
            executor.submit(analyze_deviation_no_context, dev, provider): i
            for i, dev in enumerate(deviations)
        }

        for future in tqdm(
            as_completed(futures),
            total=len(deviations),
            desc="Analyzing (No Context)",
        ):

            idx = futures[future]

            try:
                results[idx] = future.result()
            except Exception as e:
                results[idx] = (None, f"ERROR: {e}", 0, 0)

    rule_list = [r[0] for r in results]
    reason_list = [r[1] for r in results]
    input_tokens_list = [r[2] for r in results]
    output_tokens_list = [r[3] for r in results]

    return rule_list, reason_list, input_tokens_list, output_tokens_list


# ─── DATA LOADING ───────────────────────────────────────────────

def load_inspection_json(file_path):

    with open(file_path) as f:
        data = json.load(f)

    df = pd.DataFrame(data)

    if "regulation_citation" in df.columns:
        df["regulation_citation"] = df["regulation_citation"].apply(
            lambda x: ", ".join(x) if isinstance(x, list) else x
        )

    return df


# ─── MAIN ───────────────────────────────────────────────────────

df_original = load_inspection_json("/home/jupyter/Ridhima/Prod_Bench/Synthetic_Data/synthetic_fda_inspection_dataset.json")
df_original = df_original[['observation','severity','regulation_citation','ground_truth_reasoning','suggested_capa']]


print('Severity-Segragation', df_original['severity'].value_counts())
print('\n')
print('\n')
print('Input df cols:', df_original.columns)
print('\n')
print(f"\nLoaded {len(df_original)} rows")


# random sample
# df_original = df_original.sample(n=100, random_state=42)


# print('\n')
# print(f"Sample size: {len(df_original)}")
# print('\n')

# ─── LOOP THROUGH ALL MODELS ────────────────────────────────────

for provider_name in MODEL_REGISTRY.keys():
    
    print("\n" + "#"*70)
    print(f"#  MODEL: {provider_name}")
    print("#"*70 + "\n")
    
    # Create a fresh copy for each model
    df = df_original.copy()


    # ─── ANALYSIS WITH RULE LIST CONTEXT ────────────────────────

    print("\n" + "="*60)
    print("ANALYSIS 1: WITH RULE LIST CONTEXT")
    print("="*60 + "\n")

    rule_list, reason_list, input_tokens_list, output_tokens_list = analyze_deviations_parallel(
        df["observation"].tolist(),
        provider=provider_name,
    )

    df["llm_rule_citation"] = rule_list
    df["llm_explanation"] = reason_list


    # ─── ANALYSIS WITHOUT RULE LIST CONTEXT ─────────────────────────

    print("\n" + "="*60)
    print("ANALYSIS 2: WITHOUT RULE LIST CONTEXT (LLM Knowledge)")
    print("="*60 + "\n")

    rule_list_nc, reason_list_nc, input_tokens_list_nc, output_tokens_list_nc = analyze_deviations_parallel_no_context(
        df["observation"].tolist(),
        provider=provider_name,
    )

    df["llm_rule_citation_no_context"] = rule_list_nc
    df["llm_explanation_no_context"] = reason_list_nc


    print("\n" + "="*60)
    print("RESULTS PREVIEW")
    print("="*60 + "\n")

    print("WITH CONTEXT:")
    print(
        df[
            ["observation", "llm_rule_citation", "llm_explanation"]
        ].head(3).to_string(index=False)
    )

    print("\n" + "-"*60 + "\n")

    print("WITHOUT CONTEXT (LLM Knowledge):")
    print(
        df[
            ["observation", "llm_rule_citation_no_context", "llm_explanation_no_context"]
        ].head(3).to_string(index=False)
    )


    # ─── PARSE FAILURES ─────────────────────────────────────────────

    failed = df["llm_rule_citation"].str.contains("PARSE_ERROR|ERROR", na=True).sum()
    failed_nc = df["llm_rule_citation_no_context"].str.contains("PARSE_ERROR|ERROR", na=True).sum()

    print("\n" + "="*60)
    print("PARSE FAILURES")
    print("="*60 + "\n")
    print(f"With context: {failed}/{len(df)}")
    print(f"Without context: {failed_nc}/{len(df)}")


    # ─── TOKEN SUMMARY ──────────────────────────────────────────────

    total_input = sum(input_tokens_list)
    total_output = sum(output_tokens_list)

    total_input_nc = sum(input_tokens_list_nc)
    total_output_nc = sum(output_tokens_list_nc)

    print("\n" + "="*60)
    print("TOKEN USAGE")
    print("="*60 + "\n")

    print("WITH CONTEXT:")
    print(f"  API calls: {len(df)}")
    print(f"  Input tokens: {total_input:,}")
    print(f"  Output tokens: {total_output:,}")
    print(f"  Total tokens: {total_input + total_output:,}")

    print("\nWITHOUT CONTEXT:")
    print(f"  API calls: {len(df)}")
    print(f"  Input tokens: {total_input_nc:,}")
    print(f"  Output tokens: {total_output_nc:,}")
    print(f"  Total tokens: {total_input_nc + total_output_nc:,}")

    print("\nCOMBINED:")
    print(f"  Total API calls: {len(df) * 2}")
    print(f"  Total input tokens: {total_input + total_input_nc:,}")
    print(f"  Total output tokens: {total_output + total_output_nc:,}")
    print(f"  Grand total tokens: {total_input + total_output + total_input_nc + total_output_nc:,}")


    # ─── SAVE RESULTS ───────────────────────────────────────────────

    output_dir = "llm_call_results"
    os.makedirs(output_dir, exist_ok=True)

    output_file = os.path.join(output_dir, f"results_{provider_name.replace('.', '_')}.csv")

    df.to_csv(output_file, index=False)

    print("\n" + "="*60)
    print(f"SAVED → {output_file}")
    print("="*60)
    print("\nColumns in output:")
    print("  - observation, severity, regulation_citation, ground_truth_reasoning, suggested_capa")
    print("  - llm_rule_citation, llm_explanation (WITH context)")
    print("  - llm_rule_citation_no_context, llm_explanation_no_context (WITHOUT context)")
    print("="*60 + "\n")

print("\n" + "#"*70)
print("#  ALL MODELS COMPLETED")
print("#"*70 + "\n")