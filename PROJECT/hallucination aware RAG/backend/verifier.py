import json
import re
import os

from google import genai
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def split_claims(answer):
    claims = re.split(r'(?<=[.!?])\s+', answer)

    return [
        claim.strip()
        for claim in claims
        if claim.strip()
    ]


def verify_claim(claim, evidence):

    prompt = f"""
    You are a strict evidence verification system.

    Determine whether the claim is supported by the evidence.

    Return ONLY valid JSON in this format:
    {{
        "status": "SUPPORTED",
        "reason": "Explanation"
    }}

    Allowed statuses:
    SUPPORTED
    CONTRADICTED
    INSUFFICIENT

    Do not use outside knowledge.

    CLAIM:
    {claim}

    EVIDENCE:
    {evidence}
    """

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config={
                "response_mime_type": "application/json"
            }
        )

        result = json.loads(response.text)

        allowed = [
            "SUPPORTED",
            "CONTRADICTED",
            "INSUFFICIENT"
        ]

        if result.get("status") not in allowed:
            raise ValueError("Invalid verification status")

        return result

    except Exception as error:
        return {
            "status": "INSUFFICIENT",
            "reason": f"Verification could not be completed: {error}"
        }


def verify_answer(answer, retrieved_chunks):

    evidence = "\n\n".join(
        item["text"] for item in retrieved_chunks
    )

    claims = split_claims(answer)

    results = []

    for claim in claims:

        verification = verify_claim(
            claim,
            evidence
        )

        results.append({
            "claim": claim,
            "status": verification["status"],
            "reason": verification.get("reason", "")
        })

    return results