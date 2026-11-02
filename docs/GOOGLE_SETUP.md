# Google Setup (Gmail drafts, Google Calendar, Google Tasks)

One sign-in lets the agent work on your real Google account. It takes about
10 minutes the first time. Without it, everything still runs in mock mode.

## What the agent can do in real mode

| App | Actions | Safety default |
|---|---|---|
| Gmail | Creates drafts for any "send" / "write" / "draft" request | **Never sends.** Open the draft and press Send yourself |
| Google Calendar | Create, move (reschedule) and cancel events | Guests are **not emailed**; only email addresses become guests |
| Google Tasks | Create (with due date), complete, delete, edit notes | Priority/assignee go into the task's notes |

## 1. Create a Google Cloud project

1. Go to <https://console.cloud.google.com/> and sign in with the Google
   account you want the agent to use.
2. Click the project picker (top bar), then **New project**. Name it something like
   `cross-app-agent`, then **Create** and select it.

## 2. Enable the three APIs

In **APIs & Services → Library**, search for each and click **Enable**:

- **Gmail API**
- **Google Calendar API**
- **Google Tasks API**

## 3. Configure the OAuth consent screen

**APIs & Services → OAuth consent screen** (may be called *Google Auth Platform*):

1. User type: **External**, then **Create**.
2. Fill in an app name (e.g. `Cross-App Agent`), your email as support and
   developer contact. Save.
3. Under **Audience / Test users**, click **Add users** and add your own
   Gmail address. While the app is in *Testing*, only test users can sign in.

You don't need to submit the app for verification for personal use.

## 4. Create the OAuth client

**APIs & Services → Credentials → Create credentials → OAuth client ID**:

1. Application type: **Desktop app**. Name it anything. **Create**.
2. Click **Download JSON**.
3. Save the file in this project as:

   ```
   secrets/google_credentials.json
   ```

   (`secrets/` is git-ignored, so the file never gets committed.)

## 5. Sign in once

```bash
python run.py google-auth
```

A browser tab opens. Choose your account and approve the three permissions:

- *Manage drafts and send emails* (`gmail.compose`, used only to create drafts)
- *View and edit events on all your calendars* (`calendar.events`)
- *Create, edit, organize, and delete all your tasks* (`tasks`)

You may see "Google hasn't verified this app". That's expected for your own
test app: click **Continue**. The token is saved to `secrets/google_token.json`
and refreshes automatically from then on.

## 6. Turn on real mode

In `.env` (copy from `.env.example` if you don't have one):

```
INTEGRATION_MODE=real
```

Optional settings:

```
GOOGLE_CALENDAR_ID=primary     # or another calendar's ID
GOOGLE_TASKLIST_ID=@default    # your default "My Tasks" list
GOOGLE_TIMEZONE=Asia/Kolkata   # fallback only; the calendar's own time zone is used when available
```

## 7. Try it

```bash
python run.py app
```

Open the **Agent** page. The banner should say **🟢 Live mode**. Run the demo
request:

> Create a task to prepare the presentation, schedule a meeting with the team
> tomorrow at 3pm, and send them an email with the meeting details.

Each card gets an **Open in Google ↗** button, and the **Live in your Google
account** section at the bottom lists your open tasks, upcoming events and
latest drafts. Click **↻ Refresh** after you change something in Google.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Banner says "not signed in to Google" | Run `python run.py google-auth`, then refresh the page |
| `access_denied` / "app is in testing" during sign-in | Add your Gmail address as a **test user** (step 3) |
| "… API has not been used in project … or it is disabled" | Enable that API (step 2), wait a minute, try again |
| "Google sign-in expired or was revoked" | Run `python run.py google-auth` again. Testing-mode tokens expire after 7 days |
| Card says "No task matching …" / "No upcoming event matching …" | Complete, delete, cancel and reschedule look items up by title; use the exact title |
| Email draft has no recipient | Only real email addresses go in To:. Names like "Aditya" are listed in the result so you can add them |

To disconnect, delete `secrets/google_token.json` and remove the app at
<https://myaccount.google.com/permissions>.
