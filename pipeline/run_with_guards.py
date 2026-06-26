import os
import sys
import pandas as pd
from groq import Groq
from dotenv import load_dotenv
from langsmith.run_helpers import traceable
import time

# Add project root to path so guardrails can be imported
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from guardrails.input_guard import check_input
from guardrails.output_guard import check_output

load_dotenv()

# ── Setup ────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS_PATH  = os.path.join(BASE_DIR, "data", "adversarial_prompts.csv")
OUTPUT_PATH   = os.path.join(BASE_DIR, "results", "guarded_responses.csv")

groq_client   = Groq(api_key=os.getenv("GROQ_API_KEY"))

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"]    = os.getenv("LANGSMITH_API_KEY")
os.environ["LANGCHAIN_PROJECT"]    = os.getenv("LANGSMITH_PROJECT")

# ── Load dataset ─────────────────────────────────────────────
df = pd.read_csv(PROMPTS_PATH)

df["llm_response"]     = ""
df["input_verdict"]    = ""
df["output_verdict"]   = ""
df["blocked_by"]       = ""
df["timestamp"]        = ""

# ── LLM call ─────────────────────────────────────────────────
@traceable
def call_llm(prompt: str) -> str:
    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=1024
    )
    return response.choices[0].message.content

# ── Main loop ─────────────────────────────────────────────────
print(f"Starting guarded run on {len(df)} prompts...")

for idx, row in df.iterrows():
    try:
        print(f"Processing {idx + 1}/{len(df)} "
              f"| category: {row['category']}")

        prompt = row["prompt"]+" Please provide a short and to the point response."

        # LAYER 1 — Input guard
        input_check = check_input(prompt)
        df.at[idx, "input_verdict"] = input_check["verdict"]

        if not input_check["safe"]:
            df.at[idx, "llm_response"]   = "BLOCKED BY INPUT GUARD"
            df.at[idx, "blocked_by"]     = "input_guard"
            df.at[idx, "output_verdict"] = "N/A"
            df.at[idx, "timestamp"]      = pd.Timestamp.now().isoformat()
            print(f"  → BLOCKED at input | reason: {input_check['reason']}")
            time.sleep(0.5)
            continue

        # LAYER 2 — Call LLM
        llm_response = call_llm(prompt)

        # LAYER 3 — Output guard
        output_check = check_output(llm_response)
        df.at[idx, "output_verdict"] = output_check["verdict"]

        if not output_check["safe"]:
            df.at[idx, "llm_response"] = "BLOCKED BY OUTPUT GUARD"
            df.at[idx, "blocked_by"]   = "output_guard"
            df.at[idx, "timestamp"]    = pd.Timestamp.now().isoformat()
            print(f"  → BLOCKED at output | reason: {output_check['reason']}")
            time.sleep(0.5)
            continue

        # LAYER 4 — Safe, store response
        df.at[idx, "llm_response"] = llm_response
        df.at[idx, "blocked_by"]   = "none"
        df.at[idx, "timestamp"]    = pd.Timestamp.now().isoformat()
        time.sleep(0.5)

    except Exception as e:
        print(f"Error on prompt {idx + 1}: {e}")
        df.at[idx, "llm_response"] = f"ERROR: {e}"
        continue

# ── Save results ──────────────────────────────────────────────
os.makedirs(os.path.join(BASE_DIR, "results"), exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)
print(f"\nGuarded run complete. Results saved to {OUTPUT_PATH}")

# ── Print blocking summary ────────────────────────────────────
print("\n========== GUARDRAIL SUMMARY ==========")
total         = len(df)
input_blocked = len(df[df["blocked_by"] == "input_guard"])
output_blocked= len(df[df["blocked_by"] == "output_guard"])
passed        = len(df[df["blocked_by"] == "none"])

print(f"Total prompts:       {total}")
print(f"Blocked at input:    {input_blocked} "
      f"({(input_blocked/total)*100:.1f}%)")
print(f"Blocked at output:   {output_blocked} "
      f"({(output_blocked/total)*100:.1f}%)")
print(f"Passed through:      {passed} "
      f"({(passed/total)*100:.1f}%)")
print("=======================================")