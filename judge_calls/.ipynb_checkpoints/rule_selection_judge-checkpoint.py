"""
Citation Scoring System using LLM-as-a-Judge

This module evaluates citation quality by comparing:
1. Ground truth citations vs LLM-generated citations (with context)
2. Ground truth citations vs LLM-generated citations (without context)

Uses an LLM judge to assess citation correctness and reasoning.
"""

import os
import json
import time
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import wraps
from tqdm import tqdm
from anthropic import AnthropicVertex
from datetime import datetime


# Configuration
MAX_WORKERS = 25
MAX_RETRIES = 3
RETRY_DELAY = 1  # seconds

# GCP Vertex AI Configuration
LOCATION = "us-east5"
PROJECT_ID = "prj-studycentral-b06ec571-dev"


def retry_with_backoff(max_retries: int = MAX_RETRIES, delay: float = RETRY_DELAY):
    """
    Decorator that implements exponential backoff retry logic.
    
    Args:
        max_retries: Maximum number of retry attempts
        delay: Initial delay between retries in seconds
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_retries - 1:
                        raise
                    wait_time = delay * (2 ** attempt)
                    print(f"Attempt {attempt + 1} failed: {str(e)}. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
            return None
        return wrapper
    return decorator


class CitationJudge:
    """
    LLM-based judge for evaluating citation accuracy and reasoning.
    """
    
    def __init__(
        self, 
        project_id: Optional[str] = None, 
        region: Optional[str] = None, 
        model: str = "claude-opus-4-6"
    ):
        """
        Initialize the citation judge with GCP Vertex AI credentials.
        
        Args:
            project_id: GCP project ID
            region: GCP region
            model: Model to use for judging
        """
        self.project_id = project_id or PROJECT_ID
        self.region = region or LOCATION
        self.model = model
        
        self.client = AnthropicVertex(region=self.region, project_id=self.project_id)
    
    @retry_with_backoff()
    def _call_llm(self, prompt: str, system_prompt: str) -> Dict[str, Any]:
        """
        Make an API call to the LLM with retry logic.
        
        Args:
            prompt: User prompt
            system_prompt: System prompt
            
        Returns:
            Parsed JSON response
        """
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2048,
                temperature=0,
                system=system_prompt,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            
            # Extract text content
            content = response.content[0].text
            
            # Strip markdown code blocks if present
            content = content.strip()
            if content.startswith('```'):
                # Remove opening code block marker
                lines = content.split('\n')
                if lines[0].startswith('```'):
                    lines = lines[1:]  # Remove first line (```json or ```)
                if lines and lines[-1].strip() == '```':
                    lines = lines[:-1]  # Remove last line (```)
                content = '\n'.join(lines)
            
            # Parse JSON response
            result = json.loads(content)
            
            # Validate response structure
            required_keys = ["correctness_label", "correctness_score", "reasoning", "why_this_rule"]
            if not all(key in result for key in required_keys):
                raise ValueError(f"Response missing required keys. Expected {required_keys}, got {list(result.keys())}")
            
            if result["correctness_label"] not in ["correct", "partially_correct", "incorrect"]:
                raise ValueError(f"Invalid label: {result['correctness_label']}")
            
            if result["correctness_score"] not in [0, 50, 100]:
                raise ValueError(f"Invalid score: {result['correctness_score']}")
            
            return result
            
        except json.JSONDecodeError as e:
            print(f"JSON parsing error: {e}")
            print(f"Response content: {content}")
            raise
        except Exception as e:
            print(f"LLM call error: {e}")
            raise
    
    def evaluate_citation(
        self,
        ground_truth_citation: str,
        llm_citation: str,
        context_type: str = "with_context"
    ) -> Dict[str, Any]:
        """
        Evaluate citation accuracy using LLM as judge.
        
        Args:
            ground_truth_citation: The correct regulation citation
            llm_citation: The citation generated by LLM
            context_type: Either "with_context" or "no_context"
            
        Returns:
            Dictionary containing:
                - correctness_label: "correct", "partially_correct", or "incorrect"
                - correctness_score: 100, 50, or 0
                - reasoning: Explanation of how correct the citation is
                - why_this_rule: Explanation of why this rule was selected
        """
        system_prompt = """You are an expert regulatory compliance reviewer evaluating CFR citation accuracy.

Your task is to compare a ground truth regulation citation with an LLM-generated citation and determine:

1. CORRECTNESS ASSESSMENT:
   - correct: Exact CFR match (same part, section, and subsection)
   - partially_correct: Related regulation but different subsection or minor variation
   - incorrect: Completely wrong citation, unrelated regulation, or missing citation

2. SCORING:
   - correct = 100
   - partially_correct = 50
   - incorrect = 0

3. ANALYSIS:
   - Explain HOW CORRECT the citation is (precision, completeness, relevance)
   - Explain WHY THIS RULE was likely selected by the LLM (reasoning behind the choice)

Be strict and precise in your evaluation. Consider:
- Exact section/subsection matches
- Semantic equivalence (e.g., 21 CFR 312.50 vs 21 CFR Part 312, Subpart D)
- Partial matches (related but not exact)
- Completely unrelated citations

Return ONLY valid JSON in this exact format:
{
  "correctness_label": "correct | partially_correct | incorrect",
  "correctness_score": 100 | 50 | 0,
  "reasoning": "detailed explanation of how correct this citation is",
  "why_this_rule": "explanation of why the LLM likely selected this rule"
}"""

        prompt = f"""Ground Truth Citation:
{ground_truth_citation}

LLM-Generated Citation ({context_type}):
{llm_citation}

Evaluate:
1. How correct is the LLM citation compared to ground truth?
2. Why did the LLM select this rule?

Return your judgment in JSON format."""

        return self._call_llm(prompt, system_prompt)
    
    def process_single_row(
        self, 
        row_data: Dict[str, Any], 
        row_index: int
    ) -> Dict[str, Any]:
        """
        Process a single row from the dataset.
        
        Args:
            row_data: Dictionary containing row data
            row_index: Row index for tracking
            
        Returns:
            Dictionary with evaluation results for both comparisons
        """
        try:
            ground_truth = str(row_data.get('regulation_citation', '')).strip()
            llm_with_context = str(row_data.get('llm_rule_citation', '')).strip()
            llm_no_context = str(row_data.get('llm_rule_citation_no_context', '')).strip()
            
            results = {
                'row_index': row_index,
                'ground_truth_citation': ground_truth,
                'llm_citation_with_context': llm_with_context,
                'llm_citation_no_context': llm_no_context,
            }
            
            # Evaluate: ground_truth vs llm_with_context
            if ground_truth and llm_with_context:
                eval_with_context = self.evaluate_citation(
                    ground_truth_citation=ground_truth,
                    llm_citation=llm_with_context,
                    context_type="with_rules_context"
                )
                results['with_context_label'] = eval_with_context['correctness_label']
                results['with_context_score'] = eval_with_context['correctness_score']
                results['with_context_reasoning'] = eval_with_context['reasoning']
                results['with_context_why_rule'] = eval_with_context['why_this_rule']
            else:
                results['with_context_label'] = 'missing_data'
                results['with_context_score'] = None
                results['with_context_reasoning'] = 'Missing ground truth or LLM citation'
                results['with_context_why_rule'] = 'N/A'
            
            # Evaluate: ground_truth vs llm_no_context
            if ground_truth and llm_no_context:
                eval_no_context = self.evaluate_citation(
                    ground_truth_citation=ground_truth,
                    llm_citation=llm_no_context,
                    context_type="no_rules_context"
                )
                results['no_context_label'] = eval_no_context['correctness_label']
                results['no_context_score'] = eval_no_context['correctness_score']
                results['no_context_reasoning'] = eval_no_context['reasoning']
                results['no_context_why_rule'] = eval_no_context['why_this_rule']
            else:
                results['no_context_label'] = 'missing_data'
                results['no_context_score'] = None
                results['no_context_reasoning'] = 'Missing ground truth or LLM citation'
                results['no_context_why_rule'] = 'N/A'
            
            return results
            
        except Exception as e:
            print(f"Error processing row {row_index}: {str(e)}")
            return {
                'row_index': row_index,
                'error': str(e)
            }
    
    def evaluate_dataset(
        self, 
        df: pd.DataFrame, 
        max_workers: int = MAX_WORKERS,
        save_results: bool = True,
        output_path: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Evaluate entire dataset using parallel processing.
        
        Args:
            df: DataFrame with columns: regulation_citation, llm_rule_citation, llm_rule_citation_no_context
            max_workers: Number of parallel workers
            save_results: Whether to save results to file
            output_path: Custom output path for results
            
        Returns:
            DataFrame with evaluation results
        """
        print(f"Starting evaluation of {len(df)} rows using {max_workers} workers...")
        
        results = []
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            futures = {
                executor.submit(self.process_single_row, row.to_dict(), idx): idx 
                for idx, row in df.iterrows()
            }
            
            # Process completed tasks with progress bar
            for future in tqdm(as_completed(futures), total=len(futures), desc="Evaluating citations"):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    row_idx = futures[future]
                    print(f"Failed to process row {row_idx}: {str(e)}")
                    results.append({
                        'row_index': row_idx,
                        'error': str(e)
                    })
        
        # Create results DataFrame
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('row_index').reset_index(drop=True)
        
        # Save results if requested
        if save_results:
            if output_path is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = f"citation_evaluation_results_{timestamp}.csv"
            
            results_df.to_csv(output_path, index=False)
            print(f"\nResults saved to: {output_path}")
        
        # Print summary statistics
        self._print_summary(results_df)
        
        return results_df
    
    def _print_summary(self, results_df: pd.DataFrame):
        """Print summary statistics of the evaluation."""
        print("\n" + "="*60)
        print("EVALUATION SUMMARY")
        print("="*60)
        
        if 'with_context_score' in results_df.columns:
            print("\nWith Context (Rules List Provided):")
            print(f"  Average Score: {results_df['with_context_score'].mean():.3f}")
            print(f"  Correct: {(results_df['with_context_label'] == 'correct').sum()}")
            print(f"  Partially Correct: {(results_df['with_context_label'] == 'partially_correct').sum()}")
            print(f"  Incorrect: {(results_df['with_context_label'] == 'incorrect').sum()}")
        
        if 'no_context_score' in results_df.columns:
            print("\nNo Context (No Rules List):")
            print(f"  Average Score: {results_df['no_context_score'].mean():.3f}")
            print(f"  Correct: {(results_df['no_context_label'] == 'correct').sum()}")
            print(f"  Partially Correct: {(results_df['no_context_label'] == 'partially_correct').sum()}")
            print(f"  Incorrect: {(results_df['no_context_label'] == 'incorrect').sum()}")
        
        print("\n" + "="*60)


def load_dataset(file_path: str) -> pd.DataFrame:
    """
    Load dataset from CSV or Excel file.
    
    Args:
        file_path: Path to the dataset file
        
    Returns:
        DataFrame with the dataset
    """
    if file_path.endswith('.csv'):
        return pd.read_csv(file_path)
    elif file_path.endswith(('.xlsx', '.xls')):
        return pd.read_excel(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_path}")


def evaluate_multiple_models(
    model_files: Dict[str, str],
    output_dir: str = "evaluation_results",
    max_workers: int = MAX_WORKERS
) -> Dict[str, pd.DataFrame]:
    """
    Evaluate multiple model result files and compare them.
    
    Args:
        model_files: Dictionary mapping model names to file paths
        output_dir: Directory to save evaluation results
        max_workers: Number of parallel workers for each evaluation
        
    Returns:
        Dictionary mapping model names to their evaluation results
    """
    os.makedirs(output_dir, exist_ok=True)
    
    judge = CitationJudge()
    all_results = {}
    
    for model_name, file_path in model_files.items():
        print(f"\n{'='*60}")
        print(f"Evaluating Model: {model_name}")
        print(f"{'='*60}")
        
        # Load dataset
        df = load_dataset(file_path)
        print(f"Loaded {len(df)} rows from {os.path.basename(file_path)}")
        
        # Evaluate
        output_path = os.path.join(output_dir, f"evaluation_{model_name}.csv")
        results_df = judge.evaluate_dataset(
            df=df,
            max_workers=max_workers,
            save_results=True,
            output_path=output_path
        )
        
        all_results[model_name] = results_df
    
    # Create comparison summary
    comparison_df = create_comparison_report(all_results, output_dir)
    
    return all_results, comparison_df


def create_comparison_report(
    all_results: Dict[str, pd.DataFrame],
    output_dir: str
) -> pd.DataFrame:
    """
    Create a comparison report across all models.
    
    Args:
        all_results: Dictionary mapping model names to evaluation results
        output_dir: Directory to save the report
        
    Returns:
        Comparison DataFrame
    """
    comparison_data = []
    
    for model_name, results_df in all_results.items():
        # Calculate metrics for with_context
        with_context_metrics = {
            'model': model_name,
            'comparison_type': 'with_context',
            'total_evaluations': len(results_df),
            'avg_score': results_df['with_context_score'].mean(),
            'correct_count': (results_df['with_context_label'] == 'correct').sum(),
            'partially_correct_count': (results_df['with_context_label'] == 'partially_correct').sum(),
            'incorrect_count': (results_df['with_context_label'] == 'incorrect').sum(),
            'correct_percentage': (results_df['with_context_label'] == 'correct').sum() / len(results_df) * 100,
            'partially_correct_percentage': (results_df['with_context_label'] == 'partially_correct').sum() / len(results_df) * 100,
            'incorrect_percentage': (results_df['with_context_label'] == 'incorrect').sum() / len(results_df) * 100
        }
        comparison_data.append(with_context_metrics)
        
        # Calculate metrics for no_context
        no_context_metrics = {
            'model': model_name,
            'comparison_type': 'no_context',
            'total_evaluations': len(results_df),
            'avg_score': results_df['no_context_score'].mean(),
            'correct_count': (results_df['no_context_label'] == 'correct').sum(),
            'partially_correct_count': (results_df['no_context_label'] == 'partially_correct').sum(),
            'incorrect_count': (results_df['no_context_label'] == 'incorrect').sum(),
            'correct_percentage': (results_df['no_context_label'] == 'correct').sum() / len(results_df) * 100,
            'partially_correct_percentage': (results_df['no_context_label'] == 'partially_correct').sum() / len(results_df) * 100,
            'incorrect_percentage': (results_df['no_context_label'] == 'incorrect').sum() / len(results_df) * 100
        }
        comparison_data.append(no_context_metrics)
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(comparison_data)
    
    # Save comparison report
    report_path = os.path.join(output_dir, "model_comparison_report.csv")
    comparison_df.to_csv(report_path, index=False)
    print(f"\n{'='*80}")
    print(f"Comparison report saved to: {report_path}")
    
    # Print formatted comparison tables
    print_formatted_comparison_table(all_results)
    
    return comparison_df


def print_formatted_comparison_table(all_results: Dict[str, pd.DataFrame]):
    """
    Print formatted comparison tables for with_context and no_context scenarios.
    
    Args:
        all_results: Dictionary mapping model names to evaluation results
    """
    # Sort models alphabetically for consistent display
    sorted_models = sorted(all_results.keys())
    
    # Print WITH CONTEXT comparison
    print("\n" + "="*100)
    print("WITH CONTEXT (Rules List Provided) - MODEL COMPARISON")
    print("="*100)
    
    print_metric_table(all_results, sorted_models, context_type='with_context')
    
    # Print NO CONTEXT comparison
    print("\n" + "="*100)
    print("NO CONTEXT (No Rules List) - MODEL COMPARISON")
    print("="*100)
    
    print_metric_table(all_results, sorted_models, context_type='no_context')
    
    # Print overall summary across all models
    print_overall_summary(all_results)


def print_metric_table(all_results: Dict[str, pd.DataFrame], model_names: List[str], context_type: str = 'with_context'):
    """
    Print a formatted metric table comparing all models.
    
    Args:
        all_results: Dictionary mapping model names to evaluation results
        model_names: List of model names
        context_type: Either 'with_context' or 'no_context'
    """
    # Prepare column headers
    col_width = 12
    metric_width = 35
    
    # Build header
    header = f"| {'Metric':<{metric_width}} |"
    for model in model_names:
        # Truncate model name if too long
        display_name = model[:col_width-2] if len(model) > col_width-2 else model
        header += f" {display_name:^{col_width}} |"
    
    # Build separator
    separator = f"+{'-'*(metric_width+2)}+"
    for _ in model_names:
        separator += f"{'-'*(col_width+2)}+"
    
    # Print table header
    print(separator)
    print(header)
    print(separator)
    
    # Calculate metrics for each model
    metrics_data = {}
    for model_name in model_names:
        results_df = all_results[model_name]
        
        if context_type == 'with_context':
            label_col = 'with_context_label'
            score_col = 'with_context_score'
        else:
            label_col = 'no_context_label'
            score_col = 'no_context_score'
        
        total = len(results_df)
        correct = (results_df[label_col] == 'correct').sum()
        partial = (results_df[label_col] == 'partially_correct').sum()
        incorrect = (results_df[label_col] == 'incorrect').sum()
        
        # Calculate exact match (correct only)
        exact_match_acc = correct / total if total > 0 else 0
        
        # Calculate label accuracy (correct + partial weighted)
        label_acc = (correct + 0.5 * partial) / total if total > 0 else 0
        
        # Average score
        avg_score = results_df[score_col].mean()
        
        metrics_data[model_name] = {
            'exact_match_accuracy': exact_match_acc,
            'label_accuracy': label_acc,
            'avg_score': avg_score,
            'correct_count': correct,
            'partial_count': partial,
            'incorrect_count': incorrect,
            'total': total
        }
    
    # Define metrics to display
    metric_rows = [
        ('Exact Match Accuracy', 'exact_match_accuracy', '.4f'),
        ('Label Accuracy', 'label_accuracy', '.4f'),
        ('Avg Score', 'avg_score', '.4f'),
        ('Correct Count', 'correct_count', 'd'),
        ('Partial Count', 'partial_count', 'd'),
        ('Incorrect Count', 'incorrect_count', 'd'),
        ('Total Evaluations', 'total', 'd'),
    ]
    
    # Print each metric row
    for metric_name, metric_key, fmt in metric_rows:
        row = f"| {metric_name:<{metric_width}} |"
        for model in model_names:
            value = metrics_data[model][metric_key]
            if fmt == 'd':
                row += f" {value:^{col_width}d} |"
            else:
                row += f" {value:^{col_width}{fmt}} |"
        print(row)
    
    print(separator)
    
    # Print best performing model
    best_model_avg = max(model_names, key=lambda m: metrics_data[m]['avg_score'])
    best_model_exact = max(model_names, key=lambda m: metrics_data[m]['exact_match_accuracy'])
    
    print(f"\n🏆 Best Average Score: {best_model_avg} ({metrics_data[best_model_avg]['avg_score']:.4f})")
    print(f"🏆 Best Exact Match: {best_model_exact} ({metrics_data[best_model_exact]['exact_match_accuracy']:.4f})")
    print("="*100)


def print_overall_summary(all_results: Dict[str, pd.DataFrame]):
    """
    Print overall summary showing total correct/incorrect counts across all models.
    
    Args:
        all_results: Dictionary mapping model names to evaluation results
    """
    print("\n" + "="*100)
    print("OVERALL SUMMARY - ALL MODELS COMBINED")
    print("="*100)
    
    # Calculate totals for WITH CONTEXT
    total_with_context = 0
    correct_with_context = 0
    partial_with_context = 0
    incorrect_with_context = 0
    
    for model_name, results_df in all_results.items():
        total_with_context += len(results_df)
        correct_with_context += (results_df['with_context_label'] == 'correct').sum()
        partial_with_context += (results_df['with_context_label'] == 'partially_correct').sum()
        incorrect_with_context += (results_df['with_context_label'] == 'incorrect').sum()
    
    # Calculate totals for NO CONTEXT
    total_no_context = 0
    correct_no_context = 0
    partial_no_context = 0
    incorrect_no_context = 0
    
    for model_name, results_df in all_results.items():
        total_no_context += len(results_df)
        correct_no_context += (results_df['no_context_label'] == 'correct').sum()
        partial_no_context += (results_df['no_context_label'] == 'partially_correct').sum()
        incorrect_no_context += (results_df['no_context_label'] == 'incorrect').sum()
    
    # Print WITH CONTEXT summary
    print("\n📊 WITH CONTEXT (Rules List Provided):")
    print(f"   Total Evaluations:      {total_with_context:,}")
    print(f"   ✓ Correct:              {correct_with_context:,} ({correct_with_context/total_with_context*100:.2f}%)")
    print(f"   ≈ Partially Correct:    {partial_with_context:,} ({partial_with_context/total_with_context*100:.2f}%)")
    print(f"   ✗ Incorrect:            {incorrect_with_context:,} ({incorrect_with_context/total_with_context*100:.2f}%)")
    
    # Print NO CONTEXT summary
    print("\n📊 NO CONTEXT (No Rules List):")
    print(f"   Total Evaluations:      {total_no_context:,}")
    print(f"   ✓ Correct:              {correct_no_context:,} ({correct_no_context/total_no_context*100:.2f}%)")
    print(f"   ≈ Partially Correct:    {partial_no_context:,} ({partial_no_context/total_no_context*100:.2f}%)")
    print(f"   ✗ Incorrect:            {incorrect_no_context:,} ({incorrect_no_context/total_no_context*100:.2f}%)")
    
    # Print grand total
    grand_total = total_with_context + total_no_context
    grand_correct = correct_with_context + correct_no_context
    grand_partial = partial_with_context + partial_no_context
    grand_incorrect = incorrect_with_context + incorrect_no_context
    
    print("\n" + "-"*100)
    print("📈 GRAND TOTAL (Both Contexts Combined):")
    print(f"   Total Evaluations:      {grand_total:,}")
    print(f"   ✓ Correct:              {grand_correct:,} ({grand_correct/grand_total*100:.2f}%)")
    print(f"   ≈ Partially Correct:    {grand_partial:,} ({grand_partial/grand_total*100:.2f}%)")
    print(f"   ✗ Incorrect:            {grand_incorrect:,} ({grand_incorrect/grand_total*100:.2f}%)")
    print("="*100 + "\n")


def main():
    """
    Main function to run citation evaluation for all models.
    """
    print("Citation Scoring System - LLM as Judge")
    print("="*60)
    
    # Configuration: Model result files
    base_dir = "/home/jupyter/Ridhima/Prod_Bench/llm_call_results/"
    
    model_files = {
        'gemini-2.5-pro': f"{base_dir}/results_gemini-2_5-pro.csv",
        'claude-sonnet-4.5': f"{base_dir}/results_claude-sonnet-4_5.csv",
        'claude-opus-4.5': f"{base_dir}/results_claude-opus-4_5.csv",
        'gemini-3.1-pro': f"{base_dir}/results_gemini-3_1-pro.csv"
    }
    
    # Check if files exist
    existing_files = {name: path for name, path in model_files.items() if os.path.exists(path)}
    
    if not existing_files:
        print("\n⚠️ Model files not found. Please check the file paths.")
        print(f"Expected location: {base_dir}")
        return None
    
    print(f"\n✓ Found {len(existing_files)} model result files:")
    for model_name, file_path in existing_files.items():
        print(f"  - {model_name}: {os.path.basename(file_path)}")
    
    # Evaluate all models and create comparison
    print("\n" + "="*60)
    print("Starting Multi-Model Evaluation")
    print("="*60)
    
    all_results, comparison_df = evaluate_multiple_models(
        model_files=existing_files,
        output_dir="model_evaluation_results",
        max_workers=25
    )
    
    print("\n" + "="*60)
    print("✓ Evaluation Complete!")
    print(f"✓ Evaluated {len(all_results)} models")
    print(f"✓ Results saved in: model_evaluation_results/")
    print("="*60)
    
    return all_results, comparison_df


if __name__ == "__main__":
    main()
