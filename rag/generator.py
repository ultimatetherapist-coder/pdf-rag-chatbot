
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

from rag.config import (
    GEMINI_MODEL,
    GEMINI_TIMEOUT,
    MAX_RETRIES,
    INITIAL_RETRY_DELAY,
    BACKOFF_FACTOR,
    RETRYABLE_STATUS_CODES
)

from rag.logger import get_logger
from rag.exceptions import ConfigurationError, GenerationError

logger = get_logger(__name__)


def get_gemini_client():

    try:
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")

    except OSError as e:
        raise ConfigurationError(
            "Failed to load environment variables"
        ) from e

    if not api_key or not api_key.strip():
        raise ConfigurationError(
            "GEMINI_API_KEY not found. Check your .env file."
        )

    try:
        gemini_client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=GEMINI_TIMEOUT,
                retry_options=types.HttpRetryOptions(
                    attempts=1
                )
            )
        )

    except (APIError, ValueError, RuntimeError) as e:
        raise ConfigurationError(
            "Failed to initialize Gemini client"
        ) from e

    logger.info("Gemini client initialized successfully")

    return gemini_client


def build_prompt(context, question):

    if not context.strip():
        raise GenerationError("Context cannot be empty")

    if not question.strip():
        raise GenerationError("Question cannot be empty")

    prompt = f"""
    You are a question-answering assistant.

    Answer the question using ONLY the context provided below.

    If the answer is not present in the context,
    clearly say:
    "I don't know based on the provided document."

    Do not use outside knowledge or make up information.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    logger.debug("Prompt built successfully")

    return prompt


def generate_answer(client, prompt):

    if not prompt.strip():
        raise GenerationError("Prompt cannot be empty")

    total_attempts = MAX_RETRIES + 1

    for attempt in range(total_attempts):

        logger.info(
            "Sending request to Gemini (attempt %d/%d)",
            attempt + 1,
            total_attempts
        )

        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt
            )

            answer = response.text

        except APIError as e:

            status_code = e.code

            if status_code not in RETRYABLE_STATUS_CODES:
                raise GenerationError(
                    f"Gemini API request failed "
                    f"(status: {status_code})"
                ) from e

            if attempt == MAX_RETRIES:
                raise GenerationError(
                    f"Gemini API failed after "
                    f"{total_attempts} attempts "
                    f"(status: {status_code})"
                ) from e

            delay = INITIAL_RETRY_DELAY * (
                BACKOFF_FACTOR ** attempt
            )

            logger.warning(
                "Gemini API error %s. Retrying in %s seconds",
                status_code,
                delay
            )

            time.sleep(delay)

            continue

        except (RuntimeError, ValueError, OSError) as e:
            raise GenerationError(
                "Failed to generate answer"
            ) from e

        if not answer or not answer.strip():
            raise GenerationError(
                "Gemini returned an empty response"
            )

        logger.info("Answer generated successfully")

        return answer
