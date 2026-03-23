import os
import json
import time
import logging
from typing import Optional, Dict, Any
import pandas as pd
from tqdm import tqdm
from anthropic import AnthropicVertex
from concurrent.futures import ThreadPoolExecutor, as_completed

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
PROJECT_ID = "prj-studycentral-b06ec571-dev"
MODEL_NAME = "claude-opus-4-6"  # Judge model
LOCATION = "us-east5"
MAX_RETRIES = 3
RETRY_DELAY = 1  # seconds
MAX_WORKERS = 40  # parallel workers

# Initialize Anthropic Vertex AI client
client = AnthropicVertex(region=LOCATION, project_id=PROJECT_ID)

print("\n" + "="*80)
print("🔍 SEVERITY JUDGE CONFIGURATION")
print("="*80)
print(f"Judge Model:    {MODEL_NAME}")
print(f"Project ID:     {PROJECT_ID}")
print(f"Region:         {LOCATION}")
print(f"Max Workers:    {MAX_WORKERS}")
print(f"Max Retries:    {MAX_RETRIES}")
print("="*80 + "\n")


def build_prompt(row: pd.Series) -> str:
    """Build the evaluation prompt from DataFrame row."""
    prompt = f"""You are an expert clinical compliance auditor acting as a strict LLM judge.

Context:
Observation: {row['observation']}
Applicable Regulations: {row['regulation_citation']}
Inspection Domain: {row['inspection_domain']}
Operational Area: {row['operational_area']}
Inspection Trigger: {row['inspection_trigger']}
GxP Domain: {row['gxp_domain']}

Model Prediction:
Predicted Severity: {row['llm_severity_pred']}
Predicted Reasoning: {row['llm_reasoning_pred']}

Ground Truth:
True Severity: {row['severity']}
Ground Truth Reasoning: {row['ground_truth_reasoning']}

Task:
Evaluate:
1. Label Score: 1 if exact match else 0
2. Reasoning Score (0–5):
- 5: fully correct, strong regulatory reasoning
- 4: mostly correct
- 3: partially correct
- 2: weak
- 1: poor
- 0: incorrect

Rules:
- Do not rely on wording similarity
- Reward correct reasoning even if label is wrong
- Penalize hallucinations
- Be strict

Return ONLY valid JSON:
{{
  "label_score": int,
  "reasoning_score": int,
  "evaluation_summary": string
}}"""
    return prompt


def call_claude(prompt: str) -> Optional[str]:
    """Call Claude model via Anthropic Vertex AI with retry logic."""
    for attempt in range(MAX_RETRIES):
        try:
            response = client.messages.create(
                model=MODEL_NAME,
                max_tokens=500,  # Increased to ensure complete responses
                temperature=0,
                messages=[{"role": "user", "content": prompt}]
            )
            response_text = response.content[0].text
            
            # Log first few characters to verify response
            if response_text:
                logger.debug(f"Judge model {MODEL_NAME} returned response ({len(response_text)} chars)")
                return response_text
            else:
                logger.warning(f"Empty response from judge model on attempt {attempt + 1}")
                
        except Exception as e:
            logger.warning(f"Attempt {attempt + 1}/{MAX_RETRIES} failed: {str(e)}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)
            else:
                logger.error(f"Failed to call Claude after {MAX_RETRIES} retries")
                return None
    
    return None


def parse_response(text: str) -> Optional[Dict[str, Any]]:
    """Parse JSON response from Claude."""
    if not text:
        logger.warning("Empty response received")
        return None
    
    try:
        # Clean the response - remove markdown code blocks if present
        cleaned = text.strip()
        if cleaned.startswith("```"):
            # Extract JSON from markdown code block
            lines = cleaned.split("\n")
            # Remove ```json or ``` from start and ``` from end
            cleaned = "\n".join([l for l in lines if not l.strip().startswith("```")])
            cleaned = cleaned.strip()
        
        # Extract JSON from response
        start_idx = cleaned.find('{')
        end_idx = cleaned.rfind('}') + 1
        
        if start_idx == -1 or end_idx == 0:
            logger.warning(f"No JSON found in response. Response preview: {text[:200]}...")
            return None
        
        json_str = cleaned[start_idx:end_idx]
        result = json.loads(json_str)
        
        # Validate required fields
        required_fields = {'label_score', 'reasoning_score', 'evaluation_summary'}
        if not required_fields.issubset(result.keys()):
            logger.warning(f"Missing required fields. Got: {result.keys()}. Response: {text[:200]}...")
            return None
        
        # Validate value ranges
        if not isinstance(result['label_score'], int) or result['label_score'] not in [0, 1]:
            logger.warning(f"Invalid label_score: {result.get('label_score')}. Response: {text[:200]}...")
            return None
        
        if not isinstance(result['reasoning_score'], int) or not (0 <= result['reasoning_score'] <= 5):
            logger.warning(f"Invalid reasoning_score: {result.get('reasoning_score')}. Response: {text[:200]}...")
            return None
        
        return result
    
    except json.JSONDecodeError as e:
        logger.warning(f"JSON parsing error: {str(e)}. Response preview: {text[:300]}...")
        return None
    except Exception as e:
        logger.warning(f"Unexpected error parsing response: {str(e)}. Response preview: {text[:200]}...")
        return None


def process_single_row(idx: int, row: pd.Series) -> Dict[str, Any]:
    """Process a single row and return evaluation results."""
    try:
        prompt = build_prompt(row)
        response = call_claude(prompt)
        parsed = parse_response(response)
        
        if parsed:
            logger.info(f"Row {idx}: label_score={parsed['label_score']}, reasoning_score={parsed['reasoning_score']}")
            return {
                'index': idx,
                'label_score': parsed['label_score'],
                'reasoning_score': parsed['reasoning_score'],
                'evaluation_summary': parsed['evaluation_summary'],
                'raw_response': response[:500] if response else None  # Store truncated response for debugging
            }
        else:
            logger.error(f"Row {idx}: Failed to evaluate. Response: {response[:300] if response else 'No response'}...")
            return {
                'index': idx,
                'label_score': None,
                'reasoning_score': None,
                'evaluation_summary': "Evaluation failed - invalid response format",
                'raw_response': response[:500] if response else None
            }
    except Exception as e:
        logger.error(f"Row {idx}: Exception during processing: {str(e)}")
        return {
            'index': idx,
            'label_score': None,
            'reasoning_score': None,
            'evaluation_summary': f"Error: {str(e)}",
            'raw_response': None
        }


def process_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Process DataFrame and add evaluation scores using parallel processing."""
    print(f"\n{'='*80}")
    print(f"Starting parallel processing with {MAX_WORKERS} workers...")
    print(f"Total rows to evaluate: {len(df)}")
    print(f"{'='*80}\n")
    
    results = []
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # Submit all tasks
        futures = {
            executor.submit(process_single_row, idx, row): idx 
            for idx, row in df.iterrows()
        }
        
        # Process completed tasks with progress bar
        for future in tqdm(as_completed(futures), total=len(df), desc="Evaluating predictions"):
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                idx = futures[future]
                logger.error(f"Row {idx}: Future failed with exception: {str(e)}")
                results.append({
                    'index': idx,
                    'label_score': None,
                    'reasoning_score': None,
                    'evaluation_summary': f"Future error: {str(e)}"
                })
    
    # Sort results by index to maintain original order
    results = sorted(results, key=lambda x: x['index'])
    
    # Add results to DataFrame
    df['label_score'] = [r['label_score'] for r in results]
    df['reasoning_score'] = [r['reasoning_score'] for r in results]
    df['evaluation_summary'] = [r['evaluation_summary'] for r in results]
    df['judge_raw_response'] = [r.get('raw_response', None) for r in results]
    
    # Count failures
    failed_count = sum(1 for r in results if r['label_score'] is None)
    success_count = sum(1 for r in results if r['label_score'] is not None)
    
    print(f"\n{'='*80}")
    print(f"Processing complete!")
    print(f"Total evaluated: {len(results)}")
    print(f"Successful:      {success_count}")
    print(f"Failed:          {failed_count}")
    if failed_count > 0:
        print(f"⚠️  Warning: {failed_count} rows failed evaluation (response parsing issues)")
    print(f"{'='*80}\n")
    
    return df


def main(input_csv: str, output_csv: str) -> None:
    """Main execution function."""
    logger.info(f"Loading data from {input_csv}")
    df = pd.read_csv(input_csv)
    logger.info(f"Loaded {len(df)} rows")
    
    # Verify required columns exist
    required_cols = ['observation', 'regulation_citation', 'inspection_domain', 
                     'operational_area', 'inspection_trigger', 'gxp_domain',
                     'llm_severity_pred', 'llm_reasoning_pred', 'severity', 
                     'ground_truth_reasoning']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        logger.error(f"Missing required columns: {missing_cols}")
        raise ValueError(f"Input CSV missing required columns: {missing_cols}")
    
    # Process DataFrame
    df_results = process_dataframe(df)
    
    # Save results
    logger.info(f"Saving results to {output_csv}")
    df_results.to_csv(output_csv, index=False)
    logger.info("Processing complete")


if __name__ == "__main__":
    # Process all model results
    models = ["claude-sonnet-4_5", "claude-opus-4_5", "gemini-2_5-pro", "gemini-3_1-pro"]
    input_dir = "/home/jupyter/Ridhima/Prod_Bench/llm_call_results"
    output_dir = "/home/jupyter/Ridhima/Prod_Bench/model_evaluation_results"
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*80)
    print("SEVERITY JUDGE - EVALUATING ALL MODELS")
    print("="*80 + "\n")
    
    all_results = {}
    
    for model_name in models:
        input_file = f"{input_dir}/severity_{model_name}.csv"
        output_file = f"{output_dir}/severity_judge_{model_name}.csv"
        
        if os.path.exists(input_file):
            logger.info(f"\n{'='*80}")
            logger.info(f"📋 Evaluating Model: {model_name}")
            logger.info(f"⚖️  Using Judge: {MODEL_NAME}")
            logger.info(f"{'='*80}")
            main(input_file, output_file)
            
            # Load results for summary
            df_result = pd.read_csv(output_file)
            all_results[model_name] = df_result
        else:
            logger.warning(f"Input file not found: {input_file}")
    
    # Print summary across all models
    if all_results:
        print("\n" + "="*80)
        print("OVERALL SUMMARY - ALL MODELS")
        print("="*80 + "\n")
        
        # Prepare data for report
        report_data = []
        
        for model_name, df in all_results.items():
            total = len(df)
            label_correct = (df['label_score'] == 1).sum()
            label_incorrect = (df['label_score'] == 0).sum()
            evaluation_failed = df['label_score'].isna().sum()
            label_accuracy = label_correct / (total - evaluation_failed) * 100 if (total - evaluation_failed) > 0 else 0
            avg_reasoning_score = df['reasoning_score'].mean()
            
            # Calculate reasoning score distribution
            reasoning_scores = df['reasoning_score'].value_counts().to_dict()
            
            report_data.append({
                'Model': model_name,
                'Total_Evaluations': total,
                'Label_Correct': int(label_correct),
                'Label_Incorrect': int(label_incorrect),
                'Evaluation_Failed': int(evaluation_failed),
                'Label_Accuracy_%': round(label_accuracy, 2),
                'Avg_Reasoning_Score': round(avg_reasoning_score, 2),
                'Reasoning_Score_5': int(reasoning_scores.get(5, 0)),
                'Reasoning_Score_4': int(reasoning_scores.get(4, 0)),
                'Reasoning_Score_3': int(reasoning_scores.get(3, 0)),
                'Reasoning_Score_2': int(reasoning_scores.get(2, 0)),
                'Reasoning_Score_1': int(reasoning_scores.get(1, 0)),
                'Reasoning_Score_0': int(reasoning_scores.get(0, 0)),
            })
            
            print(f"📊 {model_name}:")
            print(f"   Total Evaluations:       {total}")
            print(f"   Label Accuracy:          {label_accuracy:.2f}% ({int(label_correct)}/{total - evaluation_failed})")
            print(f"   Avg Reasoning Score:     {avg_reasoning_score:.2f}/5")
            if evaluation_failed > 0:
                print(f"   ⚠️  Evaluation Failed:     {int(evaluation_failed)} rows")
            print()
        
        # Create report DataFrame
        report_df = pd.DataFrame(report_data)
        
        # Save report to CSV and Excel
        report_dir = "/home/jupyter/Ridhima/Prod_Bench/model_evaluation_results"
        os.makedirs(report_dir, exist_ok=True)
        
        report_csv = f"{report_dir}/severity_evaluation_report.csv"
        report_xlsx = f"{report_dir}/severity_evaluation_report.xlsx"
        
        report_df.to_csv(report_csv, index=False)
        report_df.to_excel(report_xlsx, index=False)
        
        print("="*80)
        print("📊 EVALUATION REPORT")
        print("="*80 + "\n")
        
        # Display report in terminal
        print(report_df.to_string(index=False))
        
        print("\n" + "="*80)
        print("💾 REPORT SAVED")
        print("="*80)
        print(f"📄 CSV:   {report_csv}")
        print(f"📄 Excel: {report_xlsx}")
        
        print("\n" + "="*80)
        print("✅ ALL MODELS EVALUATED SUCCESSFULLY!")
        print("="*80 + "\n")