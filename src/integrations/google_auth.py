"""One Google sign-in shared by the Gmail, Calendar and Tasks integrations.

Setup (full walkthrough in docs/GOOGLE_SETUP.md):
    1. Enable the Gmail, Google Calendar and Google Tasks APIs in a Google
       Cloud project and create an OAuth client ID of type "Desktop app".
    2. Save the downloaded JSON as secrets/google_credentials.json.
    3. Run `python run.py google-auth` — a browser opens once, you approve
       access, and a refresh token is saved to secrets/google_token.json.

After that the integrations refresh the token silently; the Streamlit app
never has to show a login screen.

Scopes are the narrowest that cover what the agent does:
    gmail.compose   create drafts (the agent never sends mail itself)
    calendar.events create / move / cancel events on your calendars
    tasks           create / complete / delete tasks
"""
from __future__ import annotations

from functools import lru_cache

SCOPES = [
    "https://www.googleapis.com/auth/gmail.compose",
    "https://www.googleapis.com/auth/calendar.events",
    "https://www.googleapis.com/auth/tasks",
]


class GoogleAuthError(RuntimeError):
    pass


def load_credentials():
    """Returns valid credentials from the saved token, refreshing if needed."""
    from config import settings

    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
    except ImportError as e:
        raise GoogleAuthError(
            "Google client libraries are missing. Run: pip install -r requirements.txt"
        ) from e

    token_file = settings.google_token_file
    if not token_file.exists():
        raise GoogleAuthError("Not signed in to Google. Run: python run.py google-auth")

    creds = Credentials.from_authorized_user_file(str(token_file), SCOPES)
    if creds.valid:
        return creds
    if creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except Exception as e:
            raise GoogleAuthError(
                f"Google sign-in expired or was revoked ({e}). Run: python run.py google-auth"
            ) from e
        token_file.write_text(creds.to_json(), encoding="utf-8")
        return creds
    raise GoogleAuthError("Saved Google token is invalid. Run: python run.py google-auth")


@lru_cache(maxsize=None)
def build_service(name: str, version: str):
    from googleapiclient.discovery import build

    return build(name, version, credentials=load_credentials(), cache_discovery=False)


def authorize() -> None:
    """Interactive one-time sign-in: opens a browser and saves the token."""
    from config import settings
    from google_auth_oauthlib.flow import InstalledAppFlow

    creds_file = settings.google_credentials_file
    if not creds_file.exists():
        raise SystemExit(
            f"OAuth client file not found at {creds_file}.\n"
            "Download it from Google Cloud Console (APIs & Services -> Credentials -> "
            "OAuth client ID -> Desktop app) and save it there. See docs/GOOGLE_SETUP.md."
        )
    flow = InstalledAppFlow.from_client_secrets_file(str(creds_file), SCOPES)
    creds = flow.run_local_server(port=0, prompt="consent")
    settings.google_token_file.parent.mkdir(parents=True, exist_ok=True)
    settings.google_token_file.write_text(creds.to_json(), encoding="utf-8")
    build_service.cache_clear()
    print(f"Signed in. Token saved to {settings.google_token_file}")
    if settings.integration_mode != "real":
        print("Set INTEGRATION_MODE=real in .env to make the agent use your Google account.")


if __name__ == "__main__":
    authorize()
