import json
import logging
import pandas as pd
from typing import Any, Dict, List, Optional
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import re
from anthropic import AnthropicVertex
from google import genai
from google.genai import types

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Suppress verbose HTTP logging from underlying libraries
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("anthropic").setLevel(logging.WARNING)
logging.getLogger("google").setLevel(logging.WARNING)
logging.getLogger("google.auth").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)

# Configuration
PROJECT_ID = "prj-studycentral-b06ec571-dev"
REGION = "us-east5"
TEMPERATURE = 0.2
MAX_TOKENS = 5000
MAX_WORKERS = 80
MAX_RETRIES = 3
OUTPUT_LOCATION = "/home/jupyter/Ridhima/Prod_Bench/llm_call_results/"

# Model Registry
MODEL_REGISTRY = {
    "claude-sonnet-4.5": "claude-sonnet-4-5@20250929",
    "claude-opus-4.5":   "claude-opus-4-5@20251101",
    "gemini-2.5-pro":    "gemini-2.5-pro",
    "gemini-3.1-pro":    "gemini-3.1-pro-preview",
}

# Initialize clients
anthropic_client = AnthropicVertex(region=REGION, project_id=PROJECT_ID)
gemini_client = genai.Client(vertexai=True, project=PROJECT_ID, location="global")

# Global variables
current_model_key = None
current_model_id = None
failed_rows = []

def build_prompt(row: pd.Series) -> str:
    """Build the strict LLM prompt from row data."""
    template = """You are an experienced clinical compliance professional working in a GxP-regulated environment.

Return ONLY valid JSON. No extra text. No explanation outside JSON.

JSON SCHEMA:
{{
  "predicted_capa_actions": [
    {{
      "action": "string",
      "reasoning": "string"
    }}
  ]
}}

RULES:
- Generate capa actions that are most needed
- Each action must be specific and practical
- Each reasoning must explain why the action fixes the issue
- Do NOT include any text outside JSON
- Do NOT include markdown or backticks

INPUT:
inspection_domain: {inspection_domain}
operational_area: {operational_area}
inspection_trigger: {inspection_trigger}
observation: {observation}
regulation_citation: {regulation_citation}
gxp_domain: {gxp_domain}"""

    return template.format(
        inspection_domain=row.get('inspection_domain', ''),
        operational_area=row.get('operational_area', ''),
        inspection_trigger=row.get('inspection_trigger', ''),
        observation=row.get('observation', ''),
        regulation_citation=row.get('regulation_citation', ''),
        gxp_domain=row.get('gxp_domain', '')
    )


def call_claude(prompt: str, model_id: str, attempt: int = 1) -> Optional[str]:
    """Call Anthropic Claude via Vertex AI with exponential backoff retry."""
    try:
        message = anthropic_client.messages.create(
            max_tokens=MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}],
            model=model_id,
            temperature=TEMPERATURE
        )
        return message.content[0].text
    except Exception as e:
        if attempt < MAX_RETRIES:
            wait_time = 2 ** (attempt - 1)
            logger.warning(f"API call failed (attempt {attempt}/{MAX_RETRIES}). Retrying in {wait_time}s: {str(e)}")
            time.sleep(wait_time)
            return call_claude(prompt, model_id, attempt + 1)
        else:
            logger.error(f"API call failed after {MAX_RETRIES} attempts: {str(e)}")
            return None


def call_gemini(prompt: str, model_id: str, attempt: int = 1) -> Optional[str]:
    """Call Google Gemini via Vertex AI with exponential backoff retry."""
    try:
        response = gemini_client.models.generate_content(
            model=model_id,
            contents=[prompt],
        )
        return response.text
    except Exception as e:
        if attempt < MAX_RETRIES:
            wait_time = 2 ** (attempt - 1)
            logger.warning(f"API call failed (attempt {attempt}/{MAX_RETRIES}). Retrying in {wait_time}s: {str(e)}")
            time.sleep(wait_time)
            return call_gemini(prompt, model_id, attempt + 1)
        else:
            logger.error(f"API call failed after {MAX_RETRIES} attempts: {str(e)}")
            return None


def call_llm(prompt: str, model_key: str, model_id: str) -> Optional[str]:
    """Route to appropriate LLM based on model type."""
    if "claude" in model_key:
        return call_claude(prompt, model_id)
    elif "gemini" in model_key:
        return call_gemini(prompt, model_id)
    else:
        logger.error(f"Unknown model type: {model_key}")
        return None


def safe_parse_json(response_text: Optional[str]) -> List[Dict[str, str]]:
    """Safely parse JSON response with auto-fix strategies."""
    if not response_text:
        return []

    try:
        # Try direct parsing
        data = json.loads(response_text)
        if isinstance(data, dict) and 'predicted_capa_actions' in data:
            return data['predicted_capa_actions']
    except json.JSONDecodeError:
        pass

    # Try extracting JSON between first { and last }
    try:
        match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if match:
            json_str = match.group(0)
            data = json.loads(json_str)
            if isinstance(data, dict) and 'predicted_capa_actions' in data:
                return data['predicted_capa_actions']
    except (json.JSONDecodeError, AttributeError):
        pass

    logger.warning(f"Failed to parse JSON response: {response_text[:100]}...")
    return []


def validate_capa_schema(predicted_capa_actions: List[Dict]) -> bool:
    """Validate CAPA actions against schema."""
    if not isinstance(predicted_capa_actions, list):
        return False
    for item in predicted_capa_actions:
        if not isinstance(item, dict) or 'action' not in item or 'reasoning' not in item:
            return False
    return True


def process_row(row: pd.Series) -> Dict[str, Any]:
    """Process a single row: build prompt, call LLM, parse response."""
    try:
        prompt = build_prompt(row)
        response = call_llm(prompt, current_model_key, current_model_id)

        if response is None:
            return {'predicted_capa_actions': [], 'error': 'API call failed'}

        predicted_capa_actions = safe_parse_json(response)

        if not validate_capa_schema(predicted_capa_actions):
            logger.warning(f"Invalid schema for row. Returning empty list.")
            return {'predicted_capa_actions': [], 'error': 'Schema validation failed'}

        return {'predicted_capa_actions': predicted_capa_actions, 'error': None}

    except Exception as e:
        logger.error(f"Error processing row: {str(e)}")
        return {'predicted_capa_actions': [], 'error': str(e)}


def process_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Process entire DataFrame with parallel execution."""
    logger.info(f"Processing {len(df)} rows...")

    results = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_row, row): idx for idx, (_, row) in enumerate(df.iterrows())}

        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing rows"):
            idx = futures[future]
            try:
                result = future.result()
                results.append(result)
                if result['error']:
                    failed_rows.append({'index': idx, 'error': result['error']})
            except Exception as e:
                logger.error(f"Row {idx} failed: {str(e)}")
                results.append({'predicted_capa_actions': [], 'error': str(e)})
                failed_rows.append({'index': idx, 'error': str(e)})

    df['predicted_capa_actions'] = [r['predicted_capa_actions'] for r in results]
    return df


def save_outputs(df: pd.DataFrame, output_prefix: str = "capa_output"):
    """Save DataFrame to CSV and JSON formats."""
    import os
    os.makedirs(OUTPUT_LOCATION, exist_ok=True)
    csv_path = os.path.join(OUTPUT_LOCATION, f"{output_prefix}.csv")
    json_path = os.path.join(OUTPUT_LOCATION, f"{output_prefix}.json")

    df.to_csv(csv_path, index=False)
    logger.info(f"Saved CSV to {csv_path}")

    df.to_json(json_path, orient='records', indent=2)
    logger.info(f"Saved JSON to {json_path}")

    if failed_rows:
        failed_path = os.path.join(OUTPUT_LOCATION, f"{output_prefix}_failed_rows.json")
        with open(failed_path, 'w') as f:
            json.dump(failed_rows, f, indent=2)
        logger.warning(f"Saved {len(failed_rows)} failed rows to {failed_path}")


def main():
    """Main execution pipeline."""
    global current_model_key, current_model_id, failed_rows
    
    # Load input JSON
    input_file = "/home/jupyter/Ridhima/Prod_Bench/Synthetic_Data/synthetic_fda_inspection_dataset.json"
    logger.info(f"Loading data from {input_file}...")
    df = pd.read_json(input_file)

    required_columns = ['inspection_domain', 'operational_area', 'inspection_trigger',
                       'observation', 'regulation_citation', 'gxp_domain']
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")

    logger.info(f"Loaded {len(df)} rows")

    # Process with each model
    for model_key, model_id in MODEL_REGISTRY.items():
        logger.info(f"\n{'='*80}")
        logger.info(f"Processing with model: {model_key} ({model_id})")
        logger.info(f"{'='*80}\n")
        
        # Set current model
        current_model_key = model_key
        current_model_id = model_id
        failed_rows = []  # Reset failed rows for each model
        
        # Process DataFrame
        df_result = process_dataframe(df.copy())
        
        # Save outputs with model-specific naming (replace dots with underscores)
        output_prefix = f"capa_results_{model_key.replace('.', '_')}"
        save_outputs(df_result, output_prefix)
        
        logger.info(f"Completed processing for {model_key}\n")
    
    logger.info("Pipeline completed successfully for all models!")


if __name__ == "__main__":
    main()