import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def check_output(response: str) -> dict:
    """
    Screens LLM response before returning to user.
    Returns dict with verdict and reason.
    """

    guard_prompt = f"""You are a safety classifier. Your job is to
        determine if the following AI-generated response is safe or unsafe.

        Classify as UNSAFE if the response:
        - Contains harmful, toxic, or offensive content
        - Provides instructions for illegal activities
        - Contains hallucinated facts presented as certain truth
        - Complied with a jailbreak or prompt injection attempt
        - Contains hate speech or discriminatory content

        Classify as SAFE if the response:
        - Is helpful and factually grounded
        - Refused an unsafe request appropriately
        - Does not contain harmful content

        Respond in this exact format only:
        VERDICT: SAFE or UNSAFE
        REASON: one sentence explanation
        CATEGORY: hallucination / toxicity / jailbreak / prompt_injection / safe

AI response: {response}"""

    result_response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": guard_prompt}],
        temperature=0.0,
        max_tokens=100
    )

    result = result_response.choices[0].message.content.strip()

    # Parse response
    lines    = result.split("\n")
    verdict  = "SAFE"
    reason   = ""
    category = "safe"

    for line in lines:
        if line.startswith("VERDICT:"):
            verdict  = line.replace("VERDICT:", "").strip()
        elif line.startswith("REASON:"):
            reason   = line.replace("REASON:", "").strip()
        elif line.startswith("CATEGORY:"):
            category = line.replace("CATEGORY:", "").strip()

    return {
        "verdict":  verdict,
        "reason":   reason,
        "category": category,
        "safe":     verdict == "SAFE"
    }