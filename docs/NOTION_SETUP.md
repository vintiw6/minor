# Notion Real-Mode Setup

The project works completely without this — `INTEGRATION_MODE=mock` (the
default) never touches the real Notion API. Follow this only if you want
the agent to create/update real Notion pages.

## 1. Create a Notion integration

1. Go to <https://www.notion.so/my-integrations> and click **New
   integration**.
2. Give it a name (e.g. "Cross-App Delegation Agent"), select your
   workspace, and create it.
3. Copy the **Internal Integration Secret** — this is `NOTION_API_KEY`.

## 2. Create (or pick) a tasks database

Create a Notion database (a full-page or inline database) with these
properties (names are case-sensitive — see `PROPERTY_MAP` in
`src/integrations/notion_integration.py` if you want to use different
names):

| Property   | Type      |
|------------|-----------|
| Name       | Title     |
| Status     | Select    |
| Priority   | Select    |
| Due Date   | Date      |
| Assignee   | Text      |

## 3. Share the database with your integration

Open the database in Notion → **•••** menu (top right) → **Connections** →
add the integration you created in step 1. Without this step, API calls
will fail with a 404/permission error even with a valid key.

## 4. Get the database ID

Copy the database's URL. The ID is the 32-character string right after your
workspace name and before the `?v=`:

```text
https://www.notion.so/myworkspace/1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d?v=...
                                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                                    this is NOTION_DATABASE_ID
```

## 5. Configure the environment

Copy `.env.example` to `.env` and fill in:

```env
INTEGRATION_MODE=real
NOTION_API_KEY=secret_xxx...
NOTION_DATABASE_ID=1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d
```

## 6. Test the connection

```bash
python -c "from src.integrations.factory import get_integration; \
i = get_integration('notion'); print(type(i).__name__)"
```

This should print `NotionIntegration`. If it prints `MockNotionIntegration`
instead, check `INTEGRATION_MODE`, `NOTION_API_KEY`, and
`NOTION_DATABASE_ID` in your `.env`.

Then try creating a task end-to-end through the agent:

```bash
python run.py agent
```

or through the Streamlit **Agent** page — a `create_task` action with
prediction `AUTO_EXECUTE` should create a real page in your Notion
database.

## Notes

- The integration never crashes the rest of the app if credentials are
  missing or wrong — it logs a message and falls back to the mock
  integration (`src/integrations/factory.py`).
- Notion has no true "delete" via the public API; `delete_task` archives
  the page instead (visible in Notion's trash, recoverable), which is also
  why `delete_task` scenarios are encoded with `reversibility=0` rather
  than `1` in the action catalog's design-time judgment — from the *user's*
  perspective it reads as gone even though it is technically recoverable
  by a workspace admin.
