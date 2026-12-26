"""Application configuration management.

This module handles loading configuration from environment variables
with sensible defaults for all settings. Supports runtime overrides
from CLI arguments.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from platformdirs import user_config_dir
from pydantic import Field
from pydantic_settings import BaseSettings

# Load environment variables from .env file
load_dotenv()


class Settings(BaseSettings):
    """Application settings loaded from environment variables.

    All settings have sensible defaults and can be overridden via
    environment variables or a .env file.

    Attributes:
        spreadsheet_id: Google Sheets spreadsheet ID from the URL.
        sheet_name: Legacy tracker tab name; the application tracker uses its
            own tab (--sheet-name / DEFAULT_TRACKER_SHEET) instead.
        ollama_model: Ollama model name for LLM extraction.
        ollama_host: Ollama server URL.
        gmail_requests_per_second: Rate limit for Gmail API requests.
        sheets_writes_per_minute: Rate limit for Sheets API writes.
        sheets_batch_size: Number of rows to batch before writing.
        state_file_path: Path to the processing state JSON file.
        application_db_path: Path to the SQLite application/event store.
        credentials_path: Path to Google OAuth credentials.json file.
        token_path: Path to store the OAuth token.json file.
    """

    # Google Sheets Configuration
    spreadsheet_id: str = Field(
        default="",
        description="Google Sheets spreadsheet ID",
    )
    sheet_name: str = Field(
        default="Sheet1",
        description="Name of the sheet tab",
    )

    # Ollama Configuration
    ollama_model: str = Field(
        default="qwen3.5:4b",
        description="Ollama model for extraction",
    )
    ollama_host: str = Field(
        default="http://localhost:11434",
        description="Ollama server URL",
    )

    # Rate Limiting Configuration
    gmail_requests_per_second: int = Field(
        default=40,
        description="Max Gmail API requests per second",
    )
    sheets_writes_per_minute: int = Field(
        default=50,
        description="Max Sheets API writes per minute",
    )
    sheets_batch_size: int = Field(
        default=50,
        description="Rows to batch before writing",
    )

    # State Management
    state_file_path: Path = Field(
        default=Path("processing_state.json"),
        description="Path to state file",
    )
    # Persistent application/event store
    application_db_path: Path = Field(
        default=Path("applications.sqlite"),
        description="Path to the SQLite application/event store",
    )

    # OAuth Paths
    credentials_path: Path = Field(
        default=Path("credentials.json"),
        description="Path to BYOC OAuth credentials (advanced users only)",
    )
    token_path: Path = Field(
        default=Path("token.json"),
        description="Path to OAuth token (default: platform config dir)",
    )

    class Config:
        """Pydantic settings configuration."""

        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        # Map environment variable names to field names
        env_prefix = ""

    @classmethod
    def from_env(cls) -> "Settings":
        """Create settings instance from environment variables.

        Returns:
            Settings instance with values loaded from environment.
        """
        default_token_path = Path(
            os.getenv("TOKEN_PATH")
            or str(Path(user_config_dir("lazy-email")) / "token.json")
        )
        return cls(
            spreadsheet_id=os.getenv("SPREADSHEET_ID", ""),
            sheet_name=os.getenv("SHEET_NAME", "Sheet1"),
            ollama_model=os.getenv("OLLAMA_MODEL", "qwen3.5:4b"),
            ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
            gmail_requests_per_second=int(os.getenv("GMAIL_REQUESTS_PER_SECOND", "40")),
            sheets_writes_per_minute=int(os.getenv("SHEETS_WRITES_PER_MINUTE", "50")),
            sheets_batch_size=int(os.getenv("SHEETS_BATCH_SIZE", "50")),
            state_file_path=Path(os.getenv("STATE_FILE_PATH", "processing_state.json")),
            application_db_path=Path(os.getenv("APPLICATION_DB_PATH") or "applications.sqlite"),
            credentials_path=Path(os.getenv("CREDENTIALS_PATH", "credentials.json")),
            token_path=default_token_path,
        )


# Global settings instance
_settings: Settings | None = None


def get_settings() -> Settings:
    """Get the global settings instance.

    Returns:
        The global Settings instance.
    """
    global _settings
    if _settings is None:
        _settings = Settings.from_env()
    return _settings


def update_settings(
    spreadsheet_id: str | None = None,
    sheet_name: str | None = None,
    ollama_model: str | None = None,
    application_db_path: Path | None = None,
) -> Settings:
    """Update global settings with CLI overrides.

    Args:
        spreadsheet_id: Override spreadsheet ID from CLI.
        sheet_name: Override sheet name from CLI.
        ollama_model: Override Ollama model from CLI.
        application_db_path: Override SQLite application-store path from CLI.

    Returns:
        Updated Settings instance.
    """
    global _settings
    current = get_settings()

    # Create new settings with overrides
    _settings = Settings(
        spreadsheet_id=spreadsheet_id or current.spreadsheet_id,
        sheet_name=sheet_name or current.sheet_name,
        ollama_model=ollama_model or current.ollama_model,
        ollama_host=current.ollama_host,
        gmail_requests_per_second=current.gmail_requests_per_second,
        sheets_writes_per_minute=current.sheets_writes_per_minute,
        sheets_batch_size=current.sheets_batch_size,
        state_file_path=current.state_file_path,
        application_db_path=application_db_path or current.application_db_path,
        credentials_path=current.credentials_path,
        token_path=current.token_path,
    )
    return _settings
