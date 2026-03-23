import os
import json
import pandas as pd
from anthropic import AnthropicVertex
from google import genai
from google.genai import types
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from tqdm import tqdm
from sklearn.metrics import classification_report
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings

warnings.filterwarnings("ignore")

# Hardcoded credentials
PROJECT_ID = "prj-studycentral-b06ec571-dev"
REGION = "us-east5"

# Initialize Anthropic client
anthropic_client = AnthropicVertex(
    project_id=PROJECT_ID,
    region=REGION
)

# Initialize Google GenAI client for Gemini models
gemini_client = genai.Client(
    vertexai=True, 
    project=PROJECT_ID, 
    location="global"
)

# Model registry
MODEL_REGISTRY = {
    "claude-sonnet-4_5": "claude-sonnet-4-5@20250929",
    "claude-opus-4_5":   "claude-opus-4-5@20251101",
    "gemini-2_5-pro":    "gemini-2.5-pro",
    "gemini-3_1-pro":    "gemini-3.1-pro-preview",
}

# Current model being used (will be set in main loop)
CURRENT_MODEL_NAME = None
CURRENT_MODEL_ID = None

# Flag to print prompt only once
_prompt_printed = False

# Retry decorator for API calls
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((Exception,))
)
def call_llm(system_prompt: str, user_message: str) -> str:
    """Make an LLM call with retry logic for both Claude and Gemini models."""
    global CURRENT_MODEL_NAME, CURRENT_MODEL_ID
    
    # Check if it's a Gemini model
    if CURRENT_MODEL_NAME.startswith("gemini"):
        # Gemini API call
        print(f"  → Calling Gemini API: {CURRENT_MODEL_ID}")
        combined_prompt = f"{system_prompt}\n\n{user_message}"
        response = gemini_client.models.generate_content(
            model=CURRENT_MODEL_ID,
            contents=combined_prompt
        )
        print(f"  ← Received response from Gemini ({len(response.text)} chars)")
        return response.text
    else:
        # Anthropic Claude API call
        print(f"  → Calling Claude API: {CURRENT_MODEL_ID}")
        response = anthropic_client.messages.create(
            model=CURRENT_MODEL_ID,
            max_tokens=4024,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}]
        )
        print(f"  ← Received response from Claude ({len(response.content[0].text)} chars)")
        return response.content[0].text


def format_regulations(regulations):
    """Format regulation_citation list as numbered list."""
    if isinstance(regulations, list):
        return "\n".join([f"{i+1}. {reg}" for i, reg in enumerate(regulations)])
    return str(regulations)


def call_1_blind_prediction(row: pd.Series) -> tuple:
    """CALL 1: Blind prediction without ground truth."""
    global _prompt_printed, CURRENT_MODEL_NAME
    
    regulations = format_regulations(row.get("regulation_citation", []))
    
    user_message = f"""
Inspection Finding Analysis:

Observation: {row['observation']}

Applicable Regulations:
{regulations}

Inspection Domain: {row['inspection_domain']}
Operational Area: {row['operational_area']}
Inspection Trigger: {row['inspection_trigger']}
GxP Domain: {row['gxp_domain']}

Classify the severity of this inspection finding as Minor, Major, or Critical.

You MUST respond with ONLY valid JSON in this exact format:
{{
  "severity": "Minor" or "Major" or "Critical",
  "reasoning": "your explanation here"
}}
"""
    
    system_prompt = """You are an expert GCP regulatory inspector.
Classify the severity of the following inspection finding as Minor, Major, or Critical.

CRITICAL: You MUST respond with ONLY a valid JSON object. No other text, no markdown.
Format:
{
  "severity": "Minor" or "Major" or "Critical",
  "reasoning": "brief explanation"
}"""
    
    # Print prompt only once
    if not _prompt_printed:
        print("\n" + "="*80)
        print(f"EXAMPLE PROMPT SENT TO LLM (First Row) - Model: {CURRENT_MODEL_NAME}")
        print("="*80)
        print("\n[SYSTEM PROMPT]")
        print(system_prompt)
        print("\n[USER MESSAGE]")
        print(user_message)
        print("="*80 + "\n")
        _prompt_printed = True
    
    try:
        response = call_llm(system_prompt, user_message)
        
        # Print first raw response to debug
        if not hasattr(call_1_blind_prediction, '_response_printed'):
            print("\n" + "="*80)
            print("EXAMPLE RAW LLM RESPONSE (First Row)")
            print("="*80)
            print(response)
            print("="*80 + "\n")
            call_1_blind_prediction._response_printed = True
        
        print("  → Parsing JSON response...")
        # Clean response - remove markdown code blocks if present
        cleaned_response = response.strip()
        if cleaned_response.startswith("```"):
            # Extract JSON from markdown code block
            lines = cleaned_response.split("\n")
            # Remove ```json or ``` from start and ``` from end
            cleaned_response = "\n".join([l for l in lines if not l.strip().startswith("```")])
        
        # Try to parse as JSON
        data = json.loads(cleaned_response)
        print("  ✓ JSON parsed successfully")
        
        # Try multiple possible keys for severity
        severity_pred = (
            data.get("severity") or 
            data.get("Severity") or 
            data.get("classification") or 
            data.get("severity_level") or
            "PARSE_ERROR"
        )
        
        # Try multiple possible keys for reasoning
        reasoning_pred = (
            data.get("reasoning") or 
            data.get("Reasoning") or 
            data.get("rationale") or 
            data.get("explanation") or
            data.get("justification") or
            ""
        )
        
        print(f"  ✓ Extracted severity: {severity_pred}")
        
    except (json.JSONDecodeError, ValueError, KeyError) as e:
        # Fallback: Try to extract severity from text response
        print(f"  ⚠ JSON parsing failed: {type(e).__name__}")
        severity_pred = "PARSE_ERROR"
        reasoning_pred = response if response else ""
        
        # Search for severity keywords in the response
        response_lower = response.lower()
        if "major deviation" in response_lower or "major" in response_lower[:100]:
            severity_pred = "Major"
        elif "critical" in response_lower[:100]:
            severity_pred = "Critical"
        elif "minor" in response_lower[:100]:
            severity_pred = "Minor"
        
        print(f"  → Fallback extraction: {severity_pred}")
        
        # Only print error for first few cases
        if not hasattr(call_1_blind_prediction, '_parse_error_count'):
            call_1_blind_prediction._parse_error_count = 0
        
        if call_1_blind_prediction._parse_error_count < 3:
            print(f"\n⚠ JSON Parse Error #{call_1_blind_prediction._parse_error_count + 1}: {e}")
            print(f"Extracted severity from text: {severity_pred}")
            print(f"Raw response preview: {response[:200]}...\n")
            call_1_blind_prediction._parse_error_count += 1
    
    return severity_pred, reasoning_pred


def process_row(row: pd.Series) -> dict:
    """Process a single row with LLM call."""
    row_id = row.get('id', 'unknown')
    print(f"\n[Row {row_id}] Processing inspection finding...")
    
    # Call 1: Blind prediction
    severity_pred, reasoning_pred = call_1_blind_prediction(row)
    
    # Simple scoring: 1 if correct, 0 if incorrect
    severity_correct = 1 if severity_pred == row['severity'] else 0
    
    match_symbol = "✓" if severity_correct else "✗"
    print(f"[Row {row_id}] {match_symbol} Predicted: {severity_pred} | Ground Truth: {row['severity']}")
    
    result = {
        **row.to_dict(),
        'llm_severity_pred': severity_pred,
        'llm_reasoning_pred': reasoning_pred,
        'severity_correct': severity_correct,
        'mismatch': not severity_correct
    }
    return result


def process_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Process all rows with LLM calls in parallel."""
    results = []
    errors = 0
    
    print(f"\n{'='*80}")
    print(f"Starting parallel processing with 40 workers...")
    print(f"Total rows to process: {len(df)}")
    print(f"{'='*80}\n")
    
    # Use ThreadPoolExecutor with max 15 workers for parallel processing
    with ThreadPoolExecutor(max_workers=40) as executor:
        # Submit all tasks
        futures = {executor.submit(process_row, row): idx for idx, row in df.iterrows()}
        
        # Process completed tasks with progress bar
        for future in tqdm(as_completed(futures), total=len(df), desc="Processing rows"):
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                errors += 1
                print(f"\n❌ Error processing row: {type(e).__name__}: {e}\n")
    
    print(f"\n{'='*80}")
    print(f"Processing complete! Total: {len(results)} | Errors: {errors}")
    print(f"{'='*80}\n")
    
    return pd.DataFrame(results)


def main():
    """Main execution."""
    global CURRENT_MODEL_NAME, CURRENT_MODEL_ID, _prompt_printed
    
    # Load data from JSON file
    df = pd.read_json("/home/jupyter/Ridhima/benchmarking/synthetic_fda_inspection_datasetn100.json")
    
    print(f"Loaded {len(df)} rows from JSON file")
    print(f"Will run with {len(MODEL_REGISTRY)} models: {list(MODEL_REGISTRY.keys())}")
    print("="*80 + "\n")
    
    # Loop through all models
    for idx, (model_name, model_id) in enumerate(MODEL_REGISTRY.items(), 1):
        print("\n" + "="*80)
        print(f"MODEL {idx}/{len(MODEL_REGISTRY)}: {model_name}")
        print(f"API ID: {model_id}")
        print(f"Provider: {'Google Gemini' if model_name.startswith('gemini') else 'Anthropic Claude'}")
        print("="*80 + "\n")
        
        # Set current model
        CURRENT_MODEL_NAME = model_name
        CURRENT_MODEL_ID = model_id
        
        # Reset prompt printing flag for each model
        _prompt_printed = False
        if hasattr(call_1_blind_prediction, '_response_printed'):
            delattr(call_1_blind_prediction, '_response_printed')
        if hasattr(call_1_blind_prediction, '_parse_error_count'):
            delattr(call_1_blind_prediction, '_parse_error_count')
        
        print(f"🚀 Starting severity classification pipeline with {model_name}...")
        print(f"📊 Dataset size: {len(df)} inspection findings\n")
        
        # Process all rows
        results_df = process_dataframe(df)
        
        # Save results to Excel and CSV with model name in filename
        print(f"💾 Saving results for {model_name}...")
        output_dir = "/home/jupyter/Ridhima/Prod_Bench/llm_call_results"
        output_xlsx = f"{output_dir}/severity_{model_name}.xlsx"
        output_csv = f"{output_dir}/severity_{model_name}.csv"
        
        results_df.to_excel(output_xlsx, index=False)
        results_df.to_csv(output_csv, index=False, encoding='utf-8')
        
        print(f"\n✅ Results saved successfully!")
        print(f"   📄 Excel: {output_xlsx}")
        print(f"   📄 CSV:   {output_csv}")
        print(f"   📊 Rows:  {len(results_df)}")
        
        # Calculate accuracy for this model
        accuracy = results_df['severity_correct'].mean()
        correct_count = results_df['severity_correct'].sum()
        mismatch_count = results_df['mismatch'].sum()
        
        print(f"\n📈 PERFORMANCE SUMMARY - {model_name}")
        print(f"   Accuracy:   {accuracy:.2%}")
        print(f"   Correct:    {correct_count}/{len(results_df)}")
        print(f"   Mismatches: {mismatch_count}")
        print("="*80 + "\n")
    
    print("\n" + "="*80)
    print("🎉 ALL MODELS COMPLETED SUCCESSFULLY! 🎉")
    print("="*80)
    print(f"\n✅ Processed {len(MODEL_REGISTRY)} models")
    print(f"✅ Results saved to: /home/jupyter/Ridhima/Prod_Bench/llm_call_results/")
    print(f"✅ Files generated: severity_<model_name>.xlsx and .csv")
    print("\n" + "="*80 + "\n")
    
    # # Prepare classification report
    # y_true = results_df['severity']
    # y_pred = results_df['llm_severity_pred']
    
    # # Get classification report as dict and convert to DataFrame
    # report_dict = classification_report(y_true, y_pred, zero_division=0, output_dict=True)
    # report_df = pd.DataFrame(report_dict).transpose()
    
    # # Save to Excel with multiple sheets
    # with pd.ExcelWriter("severity_results.xlsx", engine='openpyxl') as writer:
    #     results_df.to_excel(writer, sheet_name='All_Results', index=False)
        
    #     # Save mismatches
    #     mismatches_df = results_df[results_df['mismatch'] == True]
    #     mismatches_df.to_excel(writer, sheet_name='Mismatches', index=False)
        
    #     # Save classification report
    #     report_df.to_excel(writer, sheet_name='Classification_Report', index=True)
    
    # print(f"✓ Saved severity_results.xlsx")
    # print(f"  - Sheet 'All_Results': {len(results_df)} rows")
    # print(f"  - Sheet 'Mismatches': {len(mismatches_df)} rows")
    # print(f"  - Sheet 'Classification_Report': metrics table")
    
    # # Print classification report to console
    # print("\n" + "="*60)
    # print("CLASSIFICATION REPORT")
    # print("="*60)
    # print(classification_report(y_true, y_pred, zero_division=0))
    
    # # Accuracy metrics
    # print("\n" + "="*60)
    # print("SEVERITY PREDICTION ACCURACY")
    # print("="*60)
    # print(f"Accuracy: {results_df['severity_correct'].mean():.2%}")
    # print(f"Correct: {results_df['severity_correct'].sum()} / {len(results_df)}")
    # print(f"Mismatch Rate: {results_df['mismatch'].sum() / len(results_df) * 100:.1f}%")


if __name__ == "__main__":
    main()