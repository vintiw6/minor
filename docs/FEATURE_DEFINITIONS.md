# Feature Definitions

The single source of truth for these definitions in code is
[`src/data/schema.py`](../src/data/schema.py) (`FEATURE_DESCRIPTIONS`). This
document is the human-readable version; if the two ever disagree, the code
comment wins and this file should be updated to match.

All four features share the same ordinal encoding:

| Value | Level  |
|-------|--------|
| 0     | Low    |
| 1     | Medium |
| 2     | High   |

## 1. Reversibility

*How easily the action's effects can be undone.*

| Level | Meaning | Example |
|-------|---------|---------|
| 0 (Low) | Hard or impossible to undo | A sent email, a cancelled external meeting |
| 1 (Medium) | Undoable with some effort or leaves a visible trace | Editing a shared document, deleted-but-recoverable item |
| 2 (High) | Trivially undoable | Archiving an email, moving a personal reminder |

## 2. Third-Party Visibility

*How visible the action is to people other than the user.*

| Level | Meaning | Example |
|-------|---------|---------|
| 0 (Low) | Private — only the user ever sees it | Labeling your own email |
| 1 (Medium) | Visible to a small, known internal group | An internal team meeting |
| 2 (High) | Visible externally or to a wide audience | An email to a client, a company-wide announcement |

## 3. Stakes

*The consequence/importance of the action if it turns out wrong.*

| Level | Meaning | Example |
|-------|---------|---------|
| 0 (Low) | Trivial, easily shrugged off | Marking a task complete |
| 1 (Medium) | Some real but recoverable consequence | Rescheduling an internal meeting |
| 2 (High) | Financial, legal, relational, or reputational consequence | Confirming a contract change |

## 4. Ambiguity

*How much interpretation/judgment the action required from the request.*

| Level | Meaning | Example |
|-------|---------|---------|
| 0 (Low) | Fully specified, one obvious interpretation | "Move this event to 3pm" |
| 1 (Medium) | Mostly clear, minor judgment calls needed | "Reply with a status update" |
| 2 (High) | Under-specified, multiple reasonable interpretations | "Let's sync soon" |

## Why these four features and not others?

They are taken directly from the project synopsis (Section 1: "reversibility,
... visibility to third parties, the stakes involved, and the ambiguity of
the request"). The project's research question is specifically whether
*these* interpretable features predict the delegation boundary — adding more
features would change the research question, not just the implementation.

## Why 0/1/2 instead of a continuous scale?

Three levels are coarse enough for a human labeler to apply consistently in
a single elicitation session (Section 10), while still letting an
interpretable model (logistic regression / shallow decision tree) find a
non-trivial boundary. A continuous scale would demand a much larger dataset
to fit reliably and would be harder for a decision tree to turn into clean,
citable design rules (Section 28).
