from dotenv import load_dotenv
from google import genai
import os
from rag.config import GEMINI_MODEL, GEMINI_TIMEOUT

def get_gemini_client():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found! Check your .env file.")
    
    gemini_client = genai.Client(api_key=api_key)
    print("Gemini client initialized successfully")
    return gemini_client

def build_prompt(context, question):
    prompt = f"""
    You are a question-answering assistant.

    Answer the question using ONLY the context provided below.

    If the answer is not present in the context,
    clearly say: "I don't know based on the provided document."

    Do not use outside knowledge or make up information.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
    return prompt

def generate_answer(client, prompt):
     response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config={
                "http_options": {
                    "timeout": GEMINI_TIMEOUT
                }
            }
        )
     
     if not response.text:
        raise ValueError("Gemini returned an empty response.")

     return response.text