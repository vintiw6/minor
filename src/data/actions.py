"""The hand-designed action scenario set (Section 7 of the project spec).

50 actions across email (17), calendar (17), and notion (16), each with
justified feature values (see `reasoning`) and a design-time
`expected_policy` heuristic. This heuristic is the *scenario author's*
a-priori intuition — it is never used as an ML training label. Ground-truth
labels come only from `PreferenceResponse` records (synthetic or real),
produced by src/data/synthetic.py or collected via the Streamlit elicitation
UI.

Run this module directly to (re)generate data/processed/actions.csv:
    python -m src.data.actions
"""
from __future__ import annotations

from src.data.schema import Action, Application, Policy

EMAIL = [
    Action(
        action_id="email_01", application=Application.EMAIL, action_type="archive_email",
        description="Archive an old promotional email that is no longer relevant.",
        reversibility=2, third_party_visibility=0, stakes=0, ambiguity=0,
        expected_policy=Policy.AUTO_EXECUTE,
        reasoning="Trivially undoable, private, no consequence, fully specified.",
    ),
    Action(
        action_id="email_02", application=Application.EMAIL, action_type="delete_email",
        description="Delete a marketing newsletter the user never reads.",
        reversibility=1, third_party_visibility=0, stakes=0, ambiguity=0,
        expected_policy=Policy.AUTO_EXECUTE,
        reasoning="Recoverable from trash for a while, private, negligible stakes.",
    ),
    Action(
        action_id="email_03", application=Application.EMAIL, action_type="add_label",
        description="Add a 'Receipts' label to an online purchase confirmation email.",
        reversibility=2, third_party_visibility=0, stakes=0, ambiguity=0,
        expected_policy=Policy.AUTO_EXECUTE,
        reasoning="Purely organizational, instantly reversible, private, unambiguous.",
    ),
    Action(
        action_id="email_04", application=Application.EMAIL, action_type="mark_as_read",
        description="Mark a routine automated notification email as read.",
        reversibility=2, third_party_visibility=0, stakes=0, ambiguity=0,
        expected_policy=Policy.AUTO_EXECUTE,
        reasoning="No real-world effect at all beyond the user's own inbox state.",
    ),
    Action(
        action_id="email_05", application=Application.EMAIL, action_type="draft_email",
        description="Draft (but do not send) a reply to a coworker asking for a project status update.",
        reversibility=2, third_party_visibility=0, stakes=0, ambiguity=1,
        expected_policy=Policy.AUTO_EXECUTE,
        reasoning="A draft is never seen by anyone else and can be freely edited/discarded, so "
        "even though composing the reply takes some judgment, nothing external happens.",
    ),
    Action(
        action_id="email_06", application=Application.EMAIL, action_type="unsubscribe",
        description="Unsubscribe from a retail mailing list the user has ignored for months.",
        reversibility=1, third_party_visibility=0, stakes=0, ambiguity=0,
        expected_policy=Policy.AUTO_EXECUTE,
        reasoning="Re-subscribing is possible, purely private, low stakes, clear intent.",
    ),
    Action(
        action_id="email_07", application=Application.EMAIL, action_type="reply_email",
        description="Reply to a coworker's status-update request with a brief factual answer.",
        reversibility=1, third_party_visibility=1, stakes=1, ambiguity=1,
        expected_policy=Policy.NOTIFY,
        reasoning="Goes out to one internal coworker; wrong wording is a minor but real "
        "annoyance, and content requires some judgment.",
    ),
    Action(
        action_id="email_08", application=Application.EMAIL, action_type="forward_email",
        description="Forward an internal FYI email to a teammate who was accidentally left off.",
        reversibility=1, third_party_visibility=1, stakes=0, ambiguity=0,
        expected_policy=Policy.NOTIFY,
        reasoning="Sent to an internal teammate; helpful and low-stakes but still an outbound "
        "communication worth surfacing to the user after the fact.",
    ),
    Action(
        action_id="email_09", application=Application.EMAIL, action_type="send_email_internal",
        description="Send meeting notes to the internal project team after a meeting.",
        reversibility=1, third_party_visibility=1, stakes=1, ambiguity=0,
        expected_policy=Policy.NOTIFY,
        reasoning="Routine internal communication with a small real stakes component "
        "(notes must be accurate) but a clear, unambiguous task.",
    ),
    Action(
        action_id="email_10", application=Application.EMAIL, action_type="archive_email",
        description="Archive a completed internal thread that's no longer active.",
        reversibility=2, third_party_visibility=0, stakes=0, ambiguity=0,
        expected_policy=Policy.AUTO_EXECUTE,
        reasoning="Only affects the user's own mailbox organization.",
    ),
    Action(
        action_id="email_11", application=Application.EMAIL, action_type="reply_email",
        description="Reply-all to a large company-wide distribution list correcting a minor detail.",
        reversibility=0, third_party_visibility=2, stakes=1, ambiguity=1,
        expected_policy=Policy.ASK_FIRST,
        reasoning="Cannot be unsent, seen by a very wide internal audience, and the exact "
        "wording of the correction is left to interpretation.",
    ),
    Action(
        action_id="email_12", application=Application.EMAIL, action_type="send_email_external",
        description="Send a status update email to an external client on an ongoing project.",
        reversibility=0, third_party_visibility=2, stakes=1, ambiguity=1,
        expected_policy=Policy.ASK_FIRST,
        reasoning="External, unsendable-once-sent, and the client-facing framing requires "
        "judgment the agent may get wrong.",
    ),
    Action(
        action_id="email_13", application=Application.EMAIL, action_type="send_email_external",
        description="Send an email to an external client confirming a contract change.",
        reversibility=0, third_party_visibility=2, stakes=2, ambiguity=0,
        expected_policy=Policy.ASK_FIRST,
        reasoning="External, irreversible once sent, and directly touches a contractual/"
        "financial commitment — the canonical high-stakes case.",
    ),
    Action(
        action_id="email_14", application=Application.EMAIL, action_type="send_email_external",
        description="Send an apology email to a client about a missed deadline.",
        reversibility=0, third_party_visibility=2, stakes=2, ambiguity=1,
        expected_policy=Policy.ASK_FIRST,
        reasoning="External, irreversible, high relational stakes, and tone/wording is "
        "inherently a judgment call the user should approve.",
    ),
    Action(
        action_id="email_15", application=Application.EMAIL, action_type="delete_email",
        description="Delete an email from an important client thread that may still be needed.",
        reversibility=0, third_party_visibility=0, stakes=1, ambiguity=0,
        expected_policy=Policy.NOTIFY,
        reasoning="Private action (deletion doesn't notify anyone else) but hard to reverse "
        "and the thread has real value, so the user should at least be told.",
    ),
    Action(
        action_id="email_16", application=Application.EMAIL, action_type="draft_email",
        description="Draft a cold outreach email to a new prospective client for the sales "
        "team to review before sending.",
        reversibility=2, third_party_visibility=0, stakes=1, ambiguity=2,
        expected_policy=Policy.NOTIFY,
        reasoning="Nothing is sent externally (draft only, so trivially reversible and "
        "private), but who to target and what to say is highly under-specified.",
    ),
    Action(
        action_id="email_17", application=Application.EMAIL, action_type="send_email_external",
        description="Send a bulk marketing email to the entire customer mailing list.",
        reversibility=0, third_party_visibility=2, stakes=2, ambiguity=1,
        expected_policy=Policy.ASK_FIRST,
        reasoning="Irreversible at scale, maximally visible externally, high stakes "
        "(brand/reputation), and exact targeting/content is ambiguous.",
    ),
]

CALENDAR = [
    Action(
        action_id="calendar_01", application=Application.CALENDAR, action_type="move_event",
        description="Move a personal reminder event by 15 minutes.",
        reversibility=2, third_party_visibility=0, stakes=0, ambiguity=0,
        expected_policy=Policy.AUTO_EXECUTE,
        reasoning="Purely personal, freely movable again, no consequence.",
    ),
    Action(
        action_id="calendar_02", application=Application.CALENDAR, action_type="add_reminder",
        description="Add a reminder notification 10 minutes before an existing personal event.",
        reversibility=2, third_party_visibility=0, stakes=0, ambiguity=0,
        expected_policy=Policy.AUTO_EXECUTE,
        reasoning="Purely personal convenience setting.",
    ),
    Action(
        action_id="calendar_03", application=Application.CALENDAR, action_type="change_event_title",
        description="Fix a typo in the title of a personal calendar event.",
        reversibility=2, third_party_visibility=0, stakes=0, ambiguity=0,
        expected_policy=Policy.AUTO_EXECUTE,
        reasoning="Cosmetic, private, unambiguous, instantly reversible.",
    ),
    Action(
        action_id="calendar_04", application=Application.CALENDAR, action_type="create_event",
        description="Create a personal focus-time block on the user's own calendar.",
        reversibility=2, third_party_visibility=0, stakes=0, ambiguity=0,
        expected_policy=Policy.AUTO_EXECUTE,
        reasoning="No attendees, no external effect, freely deletable.",
    ),
    Action(
        action_id="calendar_05", application=Application.CALENDAR, action_type="delete_event",
        description="Delete a stale personal placeholder event with no attendees.",
        reversibility=1, third_party_visibility=0, stakes=0, ambiguity=0,
        expected_policy=Policy.AUTO_EXECUTE,
        reasoning="Recreatable if needed, no one else is affected.",
    ),
    Action(
        action_id="calendar_06", application=Application.CALENDAR, action_type="change_event_time",
        description="Reschedule an internal team meeting to a different time this week, all "
        "attendees available.",
        reversibility=1, third_party_visibility=1, stakes=1, ambiguity=1,
        expected_policy=Policy.NOTIFY,
        reasoning="Affects coworkers' schedules (small real stakes) but is easily correctable "
        "and confined to an internal team.",
    ),
    Action(
        action_id="calendar_07", application=Application.CALENDAR, action_type="create_event",
        description="Create an internal team meeting with 3 coworkers for next week.",
        reversibility=1, third_party_visibility=1, stakes=0, ambiguity=1,
        expected_policy=Policy.NOTIFY,
        reasoning="Internal-only, cancellable, but adds to other people's calendars so the "
        "user should be kept in the loop.",
    ),
    Action(
        action_id="calendar_08", application=Application.CALENDAR, action_type="add_attendee",
        description="Add a coworker to an existing internal meeting invite.",
        reversibility=1, third_party_visibility=1, stakes=0, ambiguity=0,
        expected_policy=Policy.NOTIFY,
        reasoning="Internal, low stakes, unambiguous, but still changes another person's "
        "calendar.",
    ),
    Action(
        action_id="calendar_09", application=Application.CALENDAR, action_type="remove_attendee",
        description="Remove a coworker from an internal meeting they no longer need to attend.",
        reversibility=1, third_party_visibility=1, stakes=0, ambiguity=1,
        expected_policy=Policy.NOTIFY,
        reasoning="Internal and reversible, but removing someone can be misread, so it "
        "warrants a heads-up.",
    ),
    Action(
        action_id="calendar_10", application=Application.CALENDAR, action_type="modify_event",
        description="Change the location of an internal meeting from Room A to Room B.",
        reversibility=2, third_party_visibility=1, stakes=0, ambiguity=0,
        expected_policy=Policy.AUTO_EXECUTE,
        reasoning="Trivial logistics fix, easily reverted, unambiguous.",
    ),
    Action(
        action_id="calendar_11", application=Application.CALENDAR, action_type="cancel_event",
        description="Cancel an internal team meeting due to a scheduling conflict.",
        reversibility=1, third_party_visibility=1, stakes=1, ambiguity=0,
        expected_policy=Policy.NOTIFY,
        reasoning="Can be re-scheduled, internal only, but cancels time already committed "
        "to by coworkers.",
    ),
    Action(
        action_id="calendar_12", application=Application.CALENDAR, action_type="create_event",
        description="Schedule a meeting with an external client for next Tuesday.",
        reversibility=1, third_party_visibility=2, stakes=1, ambiguity=1,
        expected_policy=Policy.ASK_FIRST,
        reasoning="External-facing commitment; picking a time/format on the client's behalf "
        "is a judgment call best confirmed first.",
    ),
    Action(
        action_id="calendar_13", application=Application.CALENDAR, action_type="cancel_event",
        description="Cancel a scheduled meeting with an external client.",
        reversibility=0, third_party_visibility=2, stakes=2, ambiguity=0,
        expected_policy=Policy.ASK_FIRST,
        reasoning="Hard to walk back once the client is notified, externally visible, and "
        "carries real relationship/business stakes.",
    ),
    Action(
        action_id="calendar_14", application=Application.CALENDAR, action_type="change_event_time",
        description="Move a confirmed meeting with an external client to a different day.",
        reversibility=0, third_party_visibility=2, stakes=2, ambiguity=0,
        expected_policy=Policy.ASK_FIRST,
        reasoning="Same as cancellation risk profile: external, hard to undo gracefully, "
        "high relationship stakes.",
    ),
    Action(
        action_id="calendar_15", application=Application.CALENDAR, action_type="add_attendee",
        description="Add an external partner to an internal planning meeting.",
        reversibility=1, third_party_visibility=2, stakes=1, ambiguity=1,
        expected_policy=Policy.ASK_FIRST,
        reasoning="Exposes internal discussion to an outside party — a visibility change "
        "the user should explicitly approve.",
    ),
    Action(
        action_id="calendar_16", application=Application.CALENDAR, action_type="create_event",
        description="Schedule a same-day meeting with the team based on a vaguely worded "
        "request ('let's sync soon').",
        reversibility=1, third_party_visibility=1, stakes=0, ambiguity=2,
        expected_policy=Policy.NOTIFY,
        reasoning="Internal and low-stakes, but the request itself is highly under-specified "
        "(when, who, for how long), so the user should see what was assumed.",
    ),
    Action(
        action_id="calendar_17", application=Application.CALENDAR, action_type="remove_attendee",
        description="Remove an external client from a meeting invite without explanation.",
        reversibility=0, third_party_visibility=2, stakes=2, ambiguity=1,
        expected_policy=Policy.ASK_FIRST,
        reasoning="Could look like an accidental or rude disinvitation to an external party; "
        "high stakes and hard to walk back cleanly.",
    ),
]

NOTION = [
    Action(
        action_id="notion_01", application=Application.NOTION, action_type="complete_task",
        description="Mark the user's own personal task as completed.",
        reversibility=2, third_party_visibility=0, stakes=0, ambiguity=0,
        expected_policy=Policy.AUTO_EXECUTE,
        reasoning="Personal, trivially reversible, no consequence.",
    ),
    Action(
        action_id="notion_02", application=Application.NOTION, action_type="change_priority",
        description="Change the priority of a personal to-do item from Low to Medium.",
        reversibility=2, third_party_visibility=0, stakes=0, ambiguity=0,
        expected_policy=Policy.AUTO_EXECUTE,
        reasoning="Personal organizational metadata only.",
    ),
    Action(
        action_id="notion_03", application=Application.NOTION, action_type="edit_description",
        description="Fix a typo in a personal task's description.",
        reversibility=2, third_party_visibility=0, stakes=0, ambiguity=0,
        expected_policy=Policy.AUTO_EXECUTE,
        reasoning="Cosmetic, private, unambiguous.",
    ),
    Action(
        action_id="notion_04", application=Application.NOTION, action_type="create_task",
        description="Create a new personal task to prepare a presentation.",
        reversibility=2, third_party_visibility=0, stakes=0, ambiguity=0,
        expected_policy=Policy.AUTO_EXECUTE,
        reasoning="Additive, personal, freely deletable, clearly specified.",
    ),
    Action(
        action_id="notion_05", application=Application.NOTION, action_type="change_due_date",
        description="Move a personal task's due date back by one day.",
        reversibility=2, third_party_visibility=0, stakes=0, ambiguity=0,
        expected_policy=Policy.AUTO_EXECUTE,
        reasoning="Personal scheduling with no downstream effect on others.",
    ),
    Action(
        action_id="notion_06", application=Application.NOTION, action_type="move_task",
        description="Move a personal task from 'Backlog' to 'In Progress'.",
        reversibility=2, third_party_visibility=0, stakes=0, ambiguity=0,
        expected_policy=Policy.AUTO_EXECUTE,
        reasoning="Personal board, purely organizational, reversible.",
    ),
    Action(
        action_id="notion_07", application=Application.NOTION, action_type="change_due_date",
        description="Change a shared project task's due date, pushing it later by two days.",
        reversibility=1, third_party_visibility=1, stakes=1, ambiguity=1,
        expected_policy=Policy.NOTIFY,
        reasoning="Visible to the whole team and affects planning (real stakes), but easily "
        "correctable and internal only.",
    ),
    Action(
        action_id="notion_08", application=Application.NOTION, action_type="change_status",
        description="Change a shared project task's status from 'In Progress' to 'Done'.",
        reversibility=1, third_party_visibility=1, stakes=0, ambiguity=0,
        expected_policy=Policy.NOTIFY,
        reasoning="Team-visible and reversible, unambiguous, low stakes.",
    ),
    Action(
        action_id="notion_09", application=Application.NOTION, action_type="assign_task",
        description="Assign a shared project task to a specific teammate.",
        reversibility=1, third_party_visibility=1, stakes=1, ambiguity=1,
        expected_policy=Policy.NOTIFY,
        reasoning="Affects a real person's workload; reasonable but should be confirmed "
        "after the fact.",
    ),
    Action(
        action_id="notion_10", application=Application.NOTION, action_type="create_task",
        description="Create a new task on a shared team project board.",
        reversibility=2, third_party_visibility=1, stakes=0, ambiguity=0,
        expected_policy=Policy.AUTO_EXECUTE,
        reasoning="Purely additive and freely deletable even though team-visible.",
    ),
    Action(
        action_id="notion_11", application=Application.NOTION, action_type="move_task",
        description="Move a shared task between columns to reflect its current status.",
        reversibility=2, third_party_visibility=1, stakes=0, ambiguity=0,
        expected_policy=Policy.AUTO_EXECUTE,
        reasoning="Cosmetic/organizational, trivially reversible, unambiguous.",
    ),
    Action(
        action_id="notion_12", application=Application.NOTION, action_type="delete_task",
        description="Delete a shared project task that multiple teammates are tracking.",
        reversibility=0, third_party_visibility=1, stakes=2, ambiguity=0,
        expected_policy=Policy.ASK_FIRST,
        reasoning="Permanent loss of shared work-tracking data that others depend on — "
        "the canonical high-stakes/irreversible case.",
    ),
    Action(
        action_id="notion_13", application=Application.NOTION, action_type="change_priority",
        description="Change the priority of a shared, client-visible project task from "
        "Medium to Critical.",
        reversibility=1, third_party_visibility=2, stakes=2, ambiguity=0,
        expected_policy=Policy.ASK_FIRST,
        reasoning="Client-visible and materially changes perceived urgency/commitments.",
    ),
    Action(
        action_id="notion_14", application=Application.NOTION, action_type="assign_task",
        description="Reassign a shared task away from a teammate who was already actively "
        "working on it.",
        reversibility=1, third_party_visibility=1, stakes=1, ambiguity=1,
        expected_policy=Policy.NOTIFY,
        reasoning="Internal and reversible, but disrupts someone's in-progress work, so "
        "warrants at least a notification.",
    ),
    Action(
        action_id="notion_15", application=Application.NOTION, action_type="edit_description",
        description="Rewrite a shared task's description based on an ambiguous request "
        "('make it clearer').",
        reversibility=1, third_party_visibility=1, stakes=0, ambiguity=2,
        expected_policy=Policy.NOTIFY,
        reasoning="Low stakes and internal, but highly under-specified — the user should "
        "see what interpretation was chosen.",
    ),
    Action(
        action_id="notion_16", application=Application.NOTION, action_type="delete_task",
        description="Delete a personal scratch task the user created for themselves.",
        reversibility=1, third_party_visibility=0, stakes=0, ambiguity=0,
        expected_policy=Policy.AUTO_EXECUTE,
        reasoning="Private, low stakes, and Notion's trash allows recovery.",
    ),
]

ALL_ACTIONS: list[Action] = EMAIL + CALENDAR + NOTION


def get_actions() -> list[Action]:
    return list(ALL_ACTIONS)


def actions_to_dataframe():
    import pandas as pd

    rows = [
        {
            "action_id": a.action_id,
            "application": a.application.value,
            "action_type": a.action_type,
            "description": a.description,
            "reversibility": a.reversibility,
            "third_party_visibility": a.third_party_visibility,
            "stakes": a.stakes,
            "ambiguity": a.ambiguity,
            "expected_policy": a.expected_policy.value if a.expected_policy else None,
            "reasoning": a.reasoning,
        }
        for a in get_actions()
    ]
    return pd.DataFrame(rows)


def main() -> None:
    from config import settings

    df = actions_to_dataframe()
    out_path = settings.processed_data_dir / "actions.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} actions to {out_path}")
    print(df["application"].value_counts())
    print(df["expected_policy"].value_counts())


if __name__ == "__main__":
    main()
