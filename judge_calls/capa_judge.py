import json
import pandas as pd
from anthropic import AnthropicVertex
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, Optional
from tqdm import tqdm
import time
import ast

# Configure logging
logging.basicConfig(level=logging.INFO)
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

# Initialize Anthropic Vertex client
client = AnthropicVertex(region=REGION, project_id=PROJECT_ID)

DEFAULT_SCORES = {
    "action_match_score": 0,
    "reasoning_quality_score": 0,
    "context_alignment_score": 0,
    "risk_coverage_score": 0,
    "final_score": 0.0,
    "justification": {
        "action_match": "parsing_failed",
        "reasoning_quality": "parsing_failed",
        "context_alignment": "parsing_failed",
        "risk_coverage": "parsing_failed"
    },
    "is_generic_prediction": True,
    "has_regulatory_reference": False,
    "covers_root_cause": False
}


def build_prompt(row: pd.Series) -> str:
    """Build the evaluation prompt from row data."""
    predicted_capa = row.get('predicted_capa_actions', '[]')
    
    # Handle different data types
    if pd.isna(predicted_capa):
        predicted_capa = '[]'
    elif isinstance(predicted_capa, str):
        try:
            # First try to parse as JSON (double quotes)
            parsed = json.loads(predicted_capa)
            predicted_capa = json.dumps(parsed, indent=2)
        except json.JSONDecodeError:
            try:
                # If JSON fails, try to parse as Python literal (single quotes)
                parsed = ast.literal_eval(predicted_capa)
                predicted_capa = json.dumps(parsed, indent=2)
            except (ValueError, SyntaxError) as e:
                # If both fail, log warning and use empty array
                logger.warning(f"Failed to parse predicted_capa_actions: {str(e)[:100]}")
                predicted_capa = '[]'
    elif isinstance(predicted_capa, list):
        # If it's already a list, convert to formatted JSON string
        predicted_capa = json.dumps(predicted_capa, indent=2)
    else:
        # Default case
        predicted_capa = '[]'

    prompt = f"""You are a strict clinical compliance evaluator.

Your task is to compare predicted CAPA actions with ground truth CAPA and reasoning.

CONTEXT:
inspection_domain: {row.get('inspection_domain', 'NA')}
operational_area: {row.get('operational_area', 'NA')}
inspection_trigger: {row.get('inspection_trigger', 'NA')}
observation: {row.get('observation', 'NA')}
regulation_citation: {row.get('regulation_citation', 'NA')}
gxp_domain: {row.get('gxp_domain', 'NA')}

GROUND TRUTH:
suggested_capa: {row.get('suggested_capa', 'NA')}
ground_truth_reasoning: {row.get('ground_truth_reasoning', 'NA')}
severity_reasoning: {row.get('severity_reasoning', 'NA')}

PREDICTION:
predicted_capa_actions: {predicted_capa}

TASK:
Evaluate across:

1. ACTION_MATCH (0–5)
2. REASONING_QUALITY (0–5)
3. CONTEXT_ALIGNMENT (0–5)
4. RISK_COVERAGE (0–5)

SCORING RULES:

* Be strict. No score inflation.
* Generic CAPA → max score 2
* Missing regulatory linkage → penalize heavily
* Weak causal reasoning → max score 2

OUTPUT STRICT JSON ONLY:

{{
"action_match_score": int,
"reasoning_quality_score": int,
"context_alignment_score": int,
"risk_coverage_score": int,
"final_score": float,
"justification": {{
"action_match": "string",
"reasoning_quality": "string",
"context_alignment": "string",
"risk_coverage": "string"
}}
}}"""
    return prompt


def call_llm(prompt: str, max_retries: int = 2) -> str:
    """Call Claude model via Anthropic with retry logic."""
    for attempt in range(max_retries):
        try:
            message = client.messages.create(
                model="claude-opus-4-6",
                max_tokens=5000,
                temperature=0.2,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            return message.content[0].text
        except Exception as e:
            logger.warning(f"LLM call attempt {attempt + 1} failed: {str(e)}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                logger.error(f"LLM call failed after {max_retries} attempts")
                raise
    return ""


def safe_json_parse(response: str) -> Dict[str, Any]:
    """Safely parse JSON response from LLM."""
    try:
        # Try to extract JSON from response
        json_start = response.find('{')
        json_end = response.rfind('}') + 1
        
        if json_start == -1 or json_end == 0:
            logger.warning("No JSON found in response")
            return DEFAULT_SCORES.copy()
        
        json_str = response[json_start:json_end]
        parsed = json.loads(json_str)
        
        # Validate required fields
        required_fields = {
            "action_match_score",
            "reasoning_quality_score",
            "context_alignment_score",
            "risk_coverage_score",
            "final_score",
            "justification"
        }
        
        if not required_fields.issubset(parsed.keys()):
            logger.warning("Missing required fields in parsed JSON")
            return DEFAULT_SCORES.copy()
        
        # Derive heuristic flags
        parsed["is_generic_prediction"] = parsed.get("action_match_score", 0) <= 2
        parsed["has_regulatory_reference"] = parsed.get("context_alignment_score", 0) >= 3
        parsed["covers_root_cause"] = parsed.get("reasoning_quality_score", 0) >= 3
        
        return parsed
        
    except json.JSONDecodeError as e:
        logger.error(f"JSON parsing error: {str(e)}")
        return DEFAULT_SCORES.copy()
    except Exception as e:
        logger.error(f"Unexpected error during parsing: {str(e)}")
        return DEFAULT_SCORES.copy()


def evaluate_row(row: pd.Series, row_idx: int) -> Dict[str, Any]:
    """Evaluate a single row."""
    try:
        # Check for empty predictions
        predicted_capa = row.get('predicted_capa_actions', '[]')
        if pd.isna(predicted_capa) or (isinstance(predicted_capa, str) and predicted_capa.strip() in ['[]', '']):
            result = DEFAULT_SCORES.copy()
            result['row_index'] = row_idx
            return result
        
        # Build and call LLM
        prompt = build_prompt(row)
        response = call_llm(prompt)
        scores = safe_json_parse(response)
        
        # Add row index to result for ordering
        scores['row_index'] = row_idx
        return scores
        
    except Exception as e:
        logger.error(f"Error evaluating row {row_idx}: {str(e)}")
        result = DEFAULT_SCORES.copy()
        result['row_index'] = row_idx
        return result


def evaluate_dataframe(df: pd.DataFrame, max_workers: int = 40) -> pd.DataFrame:
    """Evaluate all rows in parallel."""
    results = []
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks with row index
        future_to_idx = {
            executor.submit(evaluate_row, row, idx): idx 
            for idx, (_, row) in enumerate(df.iterrows())
        }
        
        # Collect results with progress bar
        for future in tqdm(
            as_completed(future_to_idx),
            total=len(future_to_idx),
            desc="Evaluating CAPA actions"
        ):
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                idx = future_to_idx[future]
                logger.error(f"Task failed for row {idx}: {str(e)}")
                result = DEFAULT_SCORES.copy()
                result['row_index'] = idx
                results.append(result)
    
    # Convert to DataFrame and sort by row_index to maintain order
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('row_index').reset_index(drop=True)
    
    # Remove row_index column as it was just for ordering
    results_df = results_df.drop(columns=['row_index'])
    
    # Concatenate original dataframe with results by index
    output_df = pd.concat([df.reset_index(drop=True), results_df], axis=1)
    
    return output_df


if __name__ == "__main__":
    import os
    import glob
    
    # Define input folder and file pattern
    input_folder = "/home/jupyter/Ridhima/Prod_Bench/llm_call_results/"
    input_files = [
        "capa_results_claude-sonnet-4_5.csv",
        "capa_results_claude-opus-4_5.csv",
        "capa_results_gemini-2_5-pro.csv",
        "capa_results_gemini-3_1-pro.csv"
    ]
    
    output_folder = "/home/jupyter/Ridhima/Prod_Bench/model_evaluation_results/"
    os.makedirs(output_folder, exist_ok=True)
    
    # Store results for comparison
    all_results = {}
    
    # Process each model file
    for input_filename in input_files:
        input_file = os.path.join(input_folder, input_filename)
        
        if not os.path.exists(input_file):
            logger.warning(f"File not found: {input_file}, skipping...")
            continue
            
        logger.info(f"\n{'='*80}")
        logger.info(f"Processing: {input_filename}")
        logger.info(f"{'='*80}")
        
        # Load data
        df = pd.read_csv(input_file)
        logger.info(f"Loaded {len(df)} rows")
        
        # Evaluate all rows
        results = evaluate_dataframe(df)
        
        # Save individual results
        output_filename = input_filename.replace('.csv', '_evaluated.csv')
        output_file = os.path.join(output_folder, output_filename)
        results.to_csv(output_file, index=False)
        logger.info(f"Saved evaluation results to {output_file}")
        
        # Extract model name and store metrics
        model_name = input_filename.replace('capa_results_', '').replace('.csv', '').replace('_', '.')
        
        all_results[model_name] = {
            'Action Match': results['action_match_score'].mean(),
            'Reasoning Quality': results['reasoning_quality_score'].mean(),
            'Context Alignment': results['context_alignment_score'].mean(),
            'Risk Coverage': results['risk_coverage_score'].mean(),
            'Final Score': results['final_score'].mean(),
            'Generic Predictions (%)': (results['is_generic_prediction'].sum() / len(results)) * 100,
            'Has Regulatory Ref (%)': (results['has_regulatory_reference'].sum() / len(results)) * 100,
            'Covers Root Cause (%)': (results['covers_root_cause'].sum() / len(results)) * 100,
            'Total Rows': len(results)
        }
    
    # Create comparison report
    if all_results:
        comparison_df = pd.DataFrame(all_results).T
        comparison_df = comparison_df.round(2)
        
        # Save comparison report
        comparison_file = os.path.join(output_folder, "model_comparison_report.csv")
        comparison_df.to_csv(comparison_file)
        logger.info(f"\nSaved comparison report to {comparison_file}")
        
        # Print comparison table
        print("\n" + "="*100)
        print("MODEL COMPARISON REPORT - CAPA EVALUATION")
        print("="*100)
        print(comparison_df.to_string())
        print("="*100)
        
        # Also create a pivoted version (metrics as rows, models as columns)
        pivot_comparison = comparison_df.T
        pivot_file = os.path.join(output_folder, "model_comparison_pivot.csv")
        pivot_comparison.to_csv(pivot_file)
        logger.info(f"Saved pivot comparison to {pivot_file}")
        
        print("\n" + "="*100)
        print("PIVOT VIEW - METRICS AS ROWS, MODELS AS COLUMNS")
        print("="*100)
        print(pivot_comparison.to_string())
        print("="*100)
    else:
        logger.error("No results to compare!")
    
    logger.info("\nPipeline completed successfully for all models!")