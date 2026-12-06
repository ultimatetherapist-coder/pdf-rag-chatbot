
from dotenv import load_dotenv
from google import genai
import os

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if api_key:
    print("API key was loaded successfully")
else:
    raise ValueError("API key not found!")

client = genai.Client(api_key=api_key)

print("Gemini client initialized successfully!")

response = client.models.generate_content(
    model="gemini-3.6-flash",
    contents="Explain RAG in simple terms.",
    config={"http_options": {"timeout": 120000}}
)

print(response.text)
