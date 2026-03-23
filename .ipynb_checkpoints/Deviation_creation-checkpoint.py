import json
import time
import re
import threading
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from anthropic import AnthropicVertex
from tqdm import tqdm

# ===============================
# LOGGING (replaces silent except)
# ===============================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("generation.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

# ===============================
# CONFIG
# ===============================
PROJECT_ID = "prj-studycentral-b06ec571-dev"
REGION = "us-east5"
# MODEL = "claude-sonnet-4-5@20250929"


# MODEL = "claude-opus-4-5@20251101"

MODEL = "claude-opus-4-6"

# MODEL = "claude-haiku-4-5@20251001"

BATCH_SIZE = 5  # Ask for N findings per API call (more efficient than 1)
NUMBER_OF_BATCHES = 50 # ? 30 batches x 5 = 150 total findings
MAX_RETRIES = 5
MAX_WORKERS = 20     # Keep lower to avoid quota exhaustion
# OUTPUT_FILE = "synthetic_fda_inspection_datasetn100.json"



OUTPUT_FILE = "/home/jupyter/Ridhima/Prod_Bench/Synthetic_Data/synthetic_fda_inspection_dataset_250.json"


# ===============================
# CLIENT
# ===============================
client = AnthropicVertex(
    region=REGION,
    project_id=PROJECT_ID
)

# ===============================
# PROMPT
# ===============================
# FIX 1: Use a plain string with explicit batch size injected at call time.
# Previously the template used {{...}} throughout and called .format(batch_size=...)
# but never inserted batch_size into the text, so the model had no count target.

from pathlib import Path

# path to your prompt file
prompt_file = Path("/home/jupyter/Ridhima/Prod_Bench/Prompts/deviation_creation_prompt.txt")

# read prompt
PROMPT_TEMPLATE = prompt_file.read_text(encoding="utf-8")

# Inject batch size
# PROMPT_TEMPLATE = PROMPT_TEMPLATE.format(batch_size=BATCH_SIZE)
PROMPT_TEMPLATE = prompt_file.read_text(encoding="utf-8")
print(PROMPT_TEMPLATE)
# ===============================
# THREAD LOCK
# ===============================
dataset_lock = threading.Lock()

# ===============================
# JSON EXTRACTION
# # ===============================
# def extract_json(text):
#     """Try progressively looser parsing strategies."""
#     # Direct parse
#     try:
#         return json.loads(text)
#     except Exception:
#         pass

#     # Strip markdown fences
#     cleaned = re.sub(r"```(?:json)?", "", text).strip()
#     try:
#         return json.loads(cleaned)
#     except Exception:
#         pass

#     # Grab first [...] block
#     match = re.search(r"\[.*\]", cleaned, re.DOTALL)
#     if match:
#         try:
#             return json.loads(match.group(0))
#         except Exception:
#             pass

#     return None


def extract_json(text):
    # Strip markdown fences
    cleaned = re.sub(r"```(?:json)?", "", text).strip().rstrip("`")

    # Direct parse
    try:
        parsed = json.loads(cleaned)
        # Handle case where model wrapped array in an object
        if isinstance(parsed, dict):
            for v in parsed.values():
                if isinstance(v, list):
                    return v
        return parsed
    except Exception:
        pass

    # Grab first [...] block
    match = re.search(r"\[.*\]", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            pass

    # Last resort: grab first {...} and wrap in list
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            return [json.loads(match.group(0))]
        except Exception:
            pass

    return None
# ===============================
# VALIDATION
# ===============================
REQUIRED_FIELDS = [
    "id", "inspection_domain", "operational_area", "severity",
    "inspection_trigger", "observation", "regulation_citation",
    "gxp_domain", "potential_risk", "root_cause",
    "suggested_capa", "ground_truth_reasoning"
]

# def validate_batch(data, expected_size):
#     if not isinstance(data, list):
#         log.warning("Validation failed: not a list")
#         return False
#     if len(data) != expected_size:
#         log.warning(f"Validation failed: expected {expected_size} items, got {len(data)}")
#         return False
#     for i, item in enumerate(data):
#         for field in REQUIRED_FIELDS:
#             if field not in item:
#                 log.warning(f"Record {i} missing field: {field}")
#                 return False
#     return True
def validate_batch(data, expected_size):
    if not isinstance(data, list):
        log.warning(f"Not a list — got type: {type(data).__name__}, value preview: {str(data)[:200]}")
        return False
    if len(data) != expected_size:
        log.warning(f"Count mismatch: expected {expected_size}, got {len(data)}")
        return False
    for i, item in enumerate(data):
        for field in REQUIRED_FIELDS:
            if field not in item:
                log.warning(f"Record {i} missing field: '{field}'")
                return False
    return True
# ===============================
# GENERATE SINGLE BATCH
# ===============================
def generate_batch(batch_id):
    prompt = PROMPT_TEMPLATE.format(batch_size=BATCH_SIZE)
    # print(prompt)
    
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=8000,
                temperature=0.9,
                messages=[{"role": "user", "content": prompt}]
            )
            text = response.content[0].text
            data = extract_json(text)

            if data and validate_batch(data, BATCH_SIZE):
                log.info(f"Batch {batch_id}: success on attempt {attempt}")
                return data
            else:
                log.warning(f"Batch {batch_id}: validation failed on attempt {attempt}")

        except Exception as e:
            # FIX 2: Log exceptions instead of silently swallowing them
            log.error(f"Batch {batch_id}: exception on attempt {attempt}: {type(e).__name__}: {e}")

        # Exponential backoff
        sleep_time = 2 ** attempt
        log.info(f"Batch {batch_id}: retrying in {sleep_time}s...")
        time.sleep(sleep_time)

    log.error(f"Batch {batch_id}: all {MAX_RETRIES} attempts failed, skipping.")
    return None

# ===============================
# MAIN
# ===============================
def run_generation():
    dataset = []
    failed_batches = 0

    log.info(f"Starting generation: {NUMBER_OF_BATCHES} batches x {BATCH_SIZE} findings = {NUMBER_OF_BATCHES * BATCH_SIZE} target records")
    log.info(f"Model: {MODEL} | Region: {REGION} | Workers: {MAX_WORKERS}")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(generate_batch, i): i
            for i in range(NUMBER_OF_BATCHES)
        }

        progress = tqdm(total=NUMBER_OF_BATCHES, desc="Generating Batches")

        for future in as_completed(futures):
            batch_id = futures[future]
            try:
                result = future.result()
            except Exception as e:
                log.error(f"Future for batch {batch_id} raised: {e}")
                result = None

            if result:
                with dataset_lock:
                    dataset.extend(result)
                    with open(OUTPUT_FILE, "w") as f:
                        json.dump(dataset, f, indent=2)
            else:
                failed_batches += 1

            progress.update(1)
            progress.set_postfix({
                "records": len(dataset),
                "failed": failed_batches
            })

        progress.close()

    log.info(f"\nGeneration Complete")
    log.info(f"Total Findings: {len(dataset)}")
    log.info(f"Failed Batches: {failed_batches}")
    log.info(f"Output saved to: {OUTPUT_FILE}")

# ===============================
# ENTRYPOINT
# ===============================
if __name__ == "__main__":
    run_generation()