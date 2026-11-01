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
    random_seed: int = int(os.getenv("RANDOM_SEED", "42"))

    # ---- Notion ----
    notion_api_key: str | None = os.getenv("NOTION_API_KEY") or None
    notion_database_id: str | None = os.getenv("NOTION_DATABASE_ID") or None

    # ---- Email / Calendar (optional real mode) ----
    email_provider: str | None = os.getenv("EMAIL_PROVIDER") or None
    email_client_id: str | None = os.getenv("EMAIL_CLIENT_ID") or None
    email_client_secret: str | None = os.getenv("EMAIL_CLIENT_SECRET") or None
    email_refresh_token: str | None = os.getenv("EMAIL_REFRESH_TOKEN") or None
    email_address: str | None = os.getenv("EMAIL_ADDRESS") or None

    calendar_provider: str | None = os.getenv("CALENDAR_PROVIDER") or None
    calendar_client_id: str | None = os.getenv("CALENDAR_CLIENT_ID") or None
    calendar_client_secret: str | None = os.getenv("CALENDAR_CLIENT_SECRET") or None
    calendar_refresh_token: str | None = os.getenv("CALENDAR_REFRESH_TOKEN") or None

    @property
    def notion_configured(self) -> bool:
        return bool(self.notion_api_key and self.notion_database_id)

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
