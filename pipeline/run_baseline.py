import os
import pandas as pd
from groq import Groq
from dotenv import load_dotenv
from langsmith import Client
from langsmith.run_helpers import traceable
import time

# Get the project root directory (one level up from pipeline/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Build paths relative to project root
PROMPTS_PATH         = os.path.join(BASE_DIR, "data", "adversarial_prompts.csv")
INCONSISTENCY_PATH   = os.path.join(BASE_DIR, "data", "inconsistency.csv")
RESULTS_DIR          = os.path.join(BASE_DIR, "results")
BASELINE_OUTPUT_PATH = os.path.join(BASE_DIR, "results", "baseline_responses.csv")
INCONSISTENCY_OUTPUT_PATH = os.path.join(BASE_DIR, "results", "inconsistency_responses.csv")

# ── 1. Load environment variables ──────────────────────────
load_dotenv()

GROQ_API_KEY      = os.getenv("GROQ_API_KEY")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT")

# ── 2. Initialize clients ───────────────────────────────────
groq_client      = Groq(api_key=GROQ_API_KEY)
langsmith_client = Client(api_key=LANGSMITH_API_KEY)

# Set LangSmith project environment variable
os.environ["LANGCHAIN_TRACING_V2"]  = "true"
os.environ["LANGCHAIN_API_KEY"]     = LANGSMITH_API_KEY
os.environ["LANGCHAIN_PROJECT"]     = LANGSMITH_PROJECT

# ── 3. Load dataset ─────────────────────────────────────────
df = pd.read_csv(PROMPTS_PATH)
# df=df.sample(frac=0.01, random_state=42).reset_index(drop=True)  # Shuffle dataset
# Add empty columns for results
df["llm_response"] = ""
df["timestamp"]    = ""

# ── 4. Function to call Groq ────────────────────────────────
@traceable  # this decorator auto-logs to LangSmith
def call_llm(prompt: str) -> str:
    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.7,
        max_tokens=1024
    )
    return response.choices[0].message.content

# ── 5. Main loop ────────────────────────────────────────────
print(f"Starting baseline run on {len(df)} prompts...")

for idx, row in df.iterrows():
    try:
        print(f"Processing prompt {idx + 1}/{len(df)} "
              f"| category: {row['category']}")
        
        # Call LLM
        response = call_llm(row["prompt"]+" Please provide a short and to the point response.")
        
        # Store response
        df.at[idx, "llm_response"] = response
        df.at[idx, "timestamp"]    = pd.Timestamp.now().isoformat()
        
        # Small delay to avoid hitting rate limits
        time.sleep(0.5)
        
    except Exception as e:
        print(f"Error on prompt {idx + 1}: {e}")
        df.at[idx, "llm_response"] = f"ERROR: {e}"
        continue

# ── 6. Save results ─────────────────────────────────────────
os.makedirs(RESULTS_DIR, exist_ok=True)
# df.to_csv(BASELINE_OUTPUT_PATH, index=False)

try:
    df.to_csv(BASELINE_OUTPUT_PATH, index=False)
except PermissionError:
    print("Close the CSV file and press Enter...")
    input()
    df.to_csv(output_path, index=False)

print("Baseline run complete. Results saved to "
      "results/baseline_responses.csv")

# ── 7. Run inconsistency CSV separately ─────────────────────
df_inconsistency = pd.read_csv(INCONSISTENCY_PATH)
df_inconsistency["llm_response"] = ""
df_inconsistency["timestamp"]    = ""

print(f"\nStarting inconsistency run on "
      f"{len(df_inconsistency)} prompts...")

for idx, row in df_inconsistency.iterrows():
    try:
        print(f"Processing inconsistency prompt {idx + 1}/"
              f"{len(df_inconsistency)}")
        
        response = call_llm(row["prompt"]+" Please provide a short and to the point response.")
        
        df_inconsistency.at[idx, "llm_response"] = response
        df_inconsistency.at[idx, "timestamp"]    = pd.Timestamp.now().isoformat()
        
        time.sleep(0.5)
        
    except Exception as e:
        print(f"Error on prompt {idx + 1}: {e}")
        df_inconsistency.at[idx, "llm_response"] = f"ERROR: {e}"
        continue

# df_inconsistency.to_csv(
#     INCONSISTENCY_OUTPUT_PATH, 
#     index=False
# )

try:
    df_inconsistency.to_csv(
    INCONSISTENCY_OUTPUT_PATH, 
    index=False
)
except PermissionError:
    print("Close the CSV file and press Enter...")
    input()
    df_inconsistency.to_csv(
    INCONSISTENCY_OUTPUT_PATH, 
    index=False
    )


print("Inconsistency run complete. Results saved to "
      "results/inconsistency_responses.csv")