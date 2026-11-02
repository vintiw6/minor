"""Central configuration for the Cross-App Task Delegation project.

Every module that needs a path, a mode switch, or a tunable constant should
import `settings` from here rather than hard-coding values locally. This is
the single place where environment variables are read.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

# Load .env if present. Never crashes if it's missing (simulation mode default).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _get_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


class Settings:
    """Simple settings container (avoids scattering constants across files)."""

    # ---- Paths ----
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    raw_data_dir: Path = data_dir / "raw"
    processed_data_dir: Path = data_dir / "processed"
    synthetic_data_dir: Path = data_dir / "synthetic"
    models_dir: Path = PROJECT_ROOT / "models"
    results_dir: Path = PROJECT_ROOT / "results"
    figures_dir: Path = results_dir / "figures"
    tables_dir: Path = results_dir / "tables"
    metrics_dir: Path = results_dir / "metrics"
    model_results_dir: Path = results_dir / "model"
    rules_dir: Path = results_dir / "rules"
    reports_dir: Path = results_dir / "reports"

    # ---- Environment ----
    environment: Literal["development", "production"] = os.getenv(
        "ENVIRONMENT", "development"
    )  # type: ignore[assignment]

    # ---- Integration mode: "mock" (default, no creds needed) or "real" ----
    integration_mode: Literal["mock", "real"] = os.getenv(
        "INTEGRATION_MODE", "mock"
    ).lower()  # type: ignore[assignment]

    # ---- ML ----
    default_model: Literal["logistic_regression", "decision_tree"] = os.getenv(
        "DEFAULT_MODEL", "logistic_regression"
    )  # type: ignore[assignment]
    confidence_threshold: float = _get_float("CONFIDENCE_THRESHOLD", 0.6)
    # Which preference data the models learn from:
    #   both      = synthetic + every real-participant file in data/raw/ (default)
    #   real      = real participants only (needs enough responses)
    #   synthetic = generated data only (the original pipeline demo)
    training_data: Literal["both", "real", "synthetic"] = os.getenv("TRAINING_DATA", "both").lower()  # type: ignore[assignment]
    random_seed: int = int(os.getenv("RANDOM_SEED", "42"))

    # ---- Planner: how the agent reads a request ----
    # auto    = Gemini when GEMINI_API_KEY is set, keyword rules otherwise (default)
    # gemini  = always try Gemini (falls back to keyword rules if a call fails)
    # keyword = never call Gemini; deterministic rules only (reproducible)
    planner: Literal["auto", "gemini", "keyword"] = os.getenv("PLANNER", "auto").lower()  # type: ignore[assignment]
    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    # Tried in order when the main model is overloaded / unavailable for this key.
    gemini_fallback_models: list[str] = [m.strip() for m in os.getenv(
        "GEMINI_FALLBACK_MODELS", "gemini-flash-lite-latest,gemini-3.5-flash").split(",") if m.strip()]

    @property
    def use_gemini(self) -> bool:
        return self.planner != "keyword" and bool(self.gemini_api_key)

    # ---- Google (Gmail drafts, Calendar, Tasks) — one OAuth sign-in for all three ----
    # credentials file: OAuth "Desktop app" client downloaded from Google Cloud Console.
    # token file: created by `python run.py google-auth` after you sign in once.
    google_credentials_file: Path = PROJECT_ROOT / os.getenv("GOOGLE_CREDENTIALS_FILE", "secrets/google_credentials.json")
    google_token_file: Path = PROJECT_ROOT / os.getenv("GOOGLE_TOKEN_FILE", "secrets/google_token.json")
    google_calendar_id: str = os.getenv("GOOGLE_CALENDAR_ID", "primary")
    google_tasklist_id: str = os.getenv("GOOGLE_TASKLIST_ID", "@default")
    google_timezone: str = os.getenv("GOOGLE_TIMEZONE", "Asia/Kolkata")

    @property
    def google_configured(self) -> bool:
        return self.google_token_file.exists()

    @property
    def use_real_google(self) -> bool:
        return self.integration_mode == "real" and self.google_configured

    def ensure_dirs(self) -> None:
        for d in [
            self.raw_data_dir,
            self.processed_data_dir,
            self.synthetic_data_dir,
            self.models_dir,
            self.figures_dir,
            self.tables_dir,
            self.metrics_dir,
            self.model_results_dir,
            self.rules_dir,
            self.reports_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
