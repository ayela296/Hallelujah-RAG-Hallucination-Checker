import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Config:
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    # Fastest models in our test (SCRUM-11 test results)
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    VERIFY_MODEL: str = os.getenv("GEMINI_VERIFY_MODEL", "gemini-3.1-flash-lite")
    DEFAULT_TIMEOUT: int = 30

    @classmethod
    def validate(cls):
        """Validates that critical environment variables exist."""
        if not cls.GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY is missing or invalid in .env file.")