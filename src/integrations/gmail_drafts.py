"""Real Gmail integration — drafts only.

Every email action the agent takes (send, draft, internal or external) is
saved as a draft in the user's Gmail. Nothing is ever sent automatically:
an email can't be unsent, so the final "Send" click stays with the user.

Recipients given only by name ("Aditya", "the team") aren't email
addresses, so the draft is created without them in the To: field and the
result says so — you fill them in when you open the draft.
"""
from __future__ import annotations

import base64
import re
from email.mime.text import MIMEText

from src.agent.action import AgentAction
from src.integrations.base import BaseEmailIntegration, ExecutionResult
from src.integrations.google_auth import build_service

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
DRAFTS_URL = "https://mail.google.com/mail/u/0/#drafts"
_COMPOSABLE = {"send_email_internal", "send_email_external", "draft_email"}


class GmailDraftIntegration(BaseEmailIntegration):
    mode = "real"

    def __init__(self):
        self.service = build_service("gmail", "v1")

    def execute(self, action: AgentAction) -> ExecutionResult:
        p = action.parameters

        def result(success: bool, message: str, **details) -> ExecutionResult:
            return ExecutionResult(
                success=success, action_id=action.action_id, application="email",
                action_type=action.action_type, message=f"[GMAIL] {message}",
                mode=self.mode, details=details,
            )

        if action.action_type not in _COMPOSABLE:
            return result(False, f"'{action.action_type}' isn't supported for Gmail yet (only new emails/drafts).")

        names = p.get("to") or p.get("recipients") or []
        addresses = [n for n in names if _EMAIL.fullmatch(str(n))]
        missing = [n for n in names if n not in addresses]

        msg = MIMEText(p.get("body") or "", "plain", "utf-8")
        msg["Subject"] = p.get("subject") or ""
        if addresses:
            msg["To"] = ", ".join(addresses)
        raw = base64.urlsafe_b64encode(msg.as_bytes()).decode()

        try:
            draft = self.service.users().drafts().create(
                userId="me", body={"message": {"raw": raw}}
            ).execute()
        except Exception as e:  # Real API calls can fail for many external reasons.
            return result(False, f"API error: {e}")

        message_id = draft.get("message", {}).get("id")
        text = "Saved a draft in Gmail"
        if action.action_type != "draft_email":
            text += " (sending is turned off for safety — open it and press Send)"
        if missing:
            text += f". Add the address for {', '.join(missing)} before sending"
        return result(
            True, text,
            draft_id=draft.get("id"), to=addresses, missing_addresses=missing,
            subject=p.get("subject"), body=p.get("body"), draft_only=True,
            link=f"{DRAFTS_URL}?compose={message_id}" if message_id else DRAFTS_URL,
        )

    def recent(self, limit: int = 5) -> list[dict]:
        drafts = self.service.users().drafts().list(userId="me", maxResults=limit).execute().get("drafts", [])
        out = []
        for d in drafts:
            full = self.service.users().drafts().get(userId="me", id=d["id"], format="metadata").execute()
            headers = {h["name"]: h["value"] for h in full.get("message", {}).get("payload", {}).get("headers", [])}
            out.append({"title": headers.get("Subject") or "(no subject)",
                        "to": headers.get("To") or "(no recipient)",
                        "link": f"{DRAFTS_URL}?compose={full.get('message', {}).get('id')}"})
        return out
