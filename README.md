# LAT: Lazy Application Tracker

> I really don't like manually putting information into spreadsheets, so here is a very personal solution.

LAT reads your Gmail, works out which jobs you applied to and where each one stands, and keeps a Google Sheet up to date for you. Everything is processed on your own computer.

**This is the newest version of LAT**, formerly `lazy-email-to-spreadsheet`. It has a new dashboard, a styled tracker, and rebuilt application tracking. See [what's new](#whats-new).

![Dashboard with application totals, reply rate, a status chart, and applications by month](docs/images/dashboard.png)

*Screenshots use made-up data.*

## What's New

- **A dashboard**: totals, reply rate, charts, offers and active applications, and recent activity
- **A tracker you can read**: color-coded statuses, real dates, filters, and links to the emails
- **Reads more of your mail**: Gmail's Updates category, where most confirmations and rejections land, plus your sent mail
- **Knows what you decided**: accepting or declining an offer, withdrawing, or confirming an interview by email updates the application
- **Finds the role**: picks up the job title wherever an email states it, and keeps the job number separate
- **More careful about stages**: "your application is under review" is no longer a recruiter screen, and an email describing the hiring process is no longer an interview
- **A shorter command**: `lat` replaces `lazy-email`

### Upgrading from `lazy-email`

1. Run `uv sync`, then use `lat` wherever you used `lazy-email`. Your login still works.
2. Run once with `--reset` so older emails are read with the new rules. This clears LAT's local database and reads your mail again from `--since`.

An existing Applications tab is upgraded in place. Formatting you added in columns A–M is replaced.

## Your Spreadsheet

LAT creates and styles two tabs. No template needed.

### Dashboard

Your offers and active applications, furthest along first. **Open** goes to the email behind the status.

![Table of offers and active applications, from accepted down to assessment](docs/images/active-applications.png)

The dashboard is redrawn whenever your data changes, so don't keep notes there.

### Applications

One row per application.

![Tracker tab with company, role, date applied, color-coded status, and latest event](docs/images/applications.png)

| Column | Description |
|--------|-------------|
| Company, Role, Location | Taken from the emails; blank when they don't say |
| Date Applied | When your application was confirmed |
| Current Status | The furthest stage reached, or the final outcome |
| Last Updated, Latest Event | Most recent activity |
| Requisition ID | The employer's job number, when an email mentions one |
| Confidence / Review Flag | How sure LAT is; "Needs review" when you should check |
| Most Recent Email, Original Application Email | Links to Gmail |

- **Your notes go in column N onward.** Columns A–M belong to LAT, and a row there is rewritten when its application changes.
- **Some columns are hidden.** Application ID and Source / Notes are how LAT matches rows. Location and Requisition ID stay hidden until an application has one.

### Statuses

| Status | Meaning |
|--------|---------|
| Submitted | Applied, including "under review" and requests to fill in a form |
| Assessment | Online assessments, and recorded or on-demand interviews |
| Recruiter screen, Interview, Final round | Live conversations |
| Offer, Accepted, Declined | An offer, and what you decided |
| Rejected, Closed | Turned down, or the position was filled or canceled |
| Withdrawn | You pulled out |

## How It Works

1. **Read**: fetches your Primary, Updates, and Sent mail since the date you choose
2. **Understand**: rules recognize the common wording; unclear emails go to a local LLM through Ollama
3. **Match**: emails about the same job become one application, even across threads
4. **Sync**: only changed rows are written to your sheet

Confirmations that never name a job are merged into one application per company, and split if a later email names the roles.

### Which Model?

The default is `qwen3.5:4b`. These are the results on 52 real emails, the kind the rules can't settle alone, on an Apple M4 with 16 GB of memory:

| Model | Correct outcome | Correct company | Typical time per email |
|-------|-----------------|-----------------|------------------------|
| **`qwen3.5:4b`** (default) | **51 of 52** | **37 of 37** | 3.7 s |
| `qwen2.5:3b` (previous default) | 47 of 52 | 36 of 37 | 1.4 s |
| `granite4.1:3b` | 46 of 52 | 37 of 37 | 1.7 s |
| `qwen3.5:2b` | 36 of 52 | 37 of 37 | 1.8 s |

That is one person's inbox, so your results may differ. On a slower computer, `--model qwen2.5:3b` is a good lighter choice. The model alone can never record an offer; that needs wording the rules recognize.

### Privacy

- Email text is processed on your computer and never sent to a cloud LLM.
- Gmail access is read-only.
- Application details go to your Google Sheet. Anyone you share the sheet with can see them.
- LAT keeps the emails it reads in a local database, `applications.sqlite`, which git ignores. For sent mail unrelated to an application, the text is not stored.

## Quick Start

You need [uv](https://docs.astral.sh/uv/), which handles Python for you, and [Ollama](https://ollama.ai/). Setup downloads the default model, Qwen 3.5 4B, which takes 3.3 GB of disk and about 3 GB of memory while running. Ollama is optional if you always use `--rules-only`.

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh
# or: brew install uv

# Get LAT
git clone https://github.com/yshiproto/lat.git
cd lat
uv sync

# Set up Google access, your sheet, and Ollama (first time only)
uv run lat setup

# Track your applications
uv run lat --since 2026-06-01
```

LAT asks for your spreadsheet's URL when it needs it. To skip that, put `SPREADSHEET_ID=your-id` in a `.env` file in the project folder.

### Google Access

LAT signs in with your own Google OAuth credentials:

1. In the [Google Cloud Console](https://console.cloud.google.com/), create a project and enable the **Gmail API** and **Google Sheets API**
2. Go to APIs & Services → Credentials, create an OAuth client ID of type **Desktop app**, and download the JSON
3. Save it as `credentials.json` in the project folder (git ignores it)

If your login expires, sign in again:

```bash
uv run lat login --reauth
```

## Usage

```bash
# Use a specific spreadsheet (URL or ID)
uv run lat --since 2026-06-01 --spreadsheet-id YOUR_SPREADSHEET_URL

# Preview without writing anything
uv run lat --since 2026-06-01 --dry-run

# Skip the LLM: faster, but unusually worded emails may be missed
uv run lat --since 2026-06-01 --rules-only

# Try it on a few emails first
uv run lat --since 2026-06-01 --max-emails 50

# Start over: clears the local database and reads everything again
uv run lat --since 2026-06-01 --reset
```

| Option | Description | Default |
|--------|-------------|---------|
| `--since` | Read emails since this date (YYYY-MM-DD) | Required |
| `--until` | Read emails before this date (YYYY-MM-DD) | None |
| `--spreadsheet-id` | Google Sheets URL or ID | From `.env`, or prompted |
| `--sheet-name` | Tracker tab to write to | Applications |
| `--model` | Ollama model to use | qwen3.5:4b |
| `--rules-only` | Never call the LLM | Off |
| `--max-emails` | Most emails to read | Unlimited |
| `--reset` | Clear local data and start fresh | Off |
| `--dry-run` | Preview without writing to Sheets | Off |
| `--apps-db` | Path to the local database | applications.sqlite |
| `--legacy-output` | Plain text output instead of progress bars | Off |
| `-v`, `--verbose` | Detailed logging | Off |

### Good to Know

- **You can stop anytime.** Progress is saved, so Ctrl+C and run it again later.
- **The first run is the slowest.** After that, only new emails are read.
- **Your spreadsheet's title gets today's date** after each run, so you can see when it was last updated.
- **It isn't perfect.** Employers word things in endless ways, so check anything that matters.

## Development

```bash
uv sync --extra dev
uv run pytest
uv run ruff check src tests
```

## License

MIT
