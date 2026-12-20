
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

env_path = Path(__file__).with_name(".env")
load_dotenv(env_path)

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError(f"GEMINI_API_KEY was not found in {env_path}")

client = genai.Client(api_key=api_key)

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="give me Binary Tree code in python"
)

print(response.text)


