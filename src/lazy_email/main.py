"""CLI entry point for lazy-email-to-spreadsheet.

This module provides the command-line interface for processing Gmail emails,
extracting job application data using a local LLM, and writing to Google Sheets.
"""

import argparse
import logging
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import NoReturn

from lazy_email.auth.google_auth import (
    AuthenticationError,
    get_credentials,
    verify_authentication,
)
from lazy_email.cli_progress import ProgressReporter, create_progress_reporter
from lazy_email.config import get_settings, update_settings
from lazy_email.gmail.client import GmailClient, GmailClientError
from lazy_email.llm.extractor import JobApplicationExtractor, LLMExtractorError
from lazy_email.models.recruiting import Application
from lazy_email.sheets.client import SheetsClient, SheetsClientError
from lazy_email.state import StateManager
from lazy_email.state.applications import ApplicationStore

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

#: Default tab for the application-centric projection. Deliberately distinct
#: from the legacy five-column tracker so old data is never rewritten.
DEFAULT_TRACKER_SHEET = "Applications"


class GracefulExit(Exception):
    """Raised when user requests graceful exit (Ctrl+C)."""

    pass


def setup_signal_handlers(state_manager: StateManager) -> None:
    """Set up signal handlers for graceful shutdown.

    Args:
        state_manager: StateManager to save on shutdown.
    """

    def handle_signal(_signum: int, _frame: object) -> NoReturn:
        print("\n\n⚠ Interrupt received. Saving progress...")
        state_manager.save()
        print("✓ Progress saved. You can resume by running the command again.")
        print(f"\n{state_manager.get_progress_summary()}")
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)


def validate_date(date_str: str) -> str:
    """Validate date string is in YYYY-MM-DD format.

    Args:
        date_str: Date string to validate.

    Returns:
        Validated date string.

    Raises:
        argparse.ArgumentTypeError: If date format is invalid.
    """
    try:
        datetime.strptime(date_str, "%Y-%m-%d")
        return date_str
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Invalid date format: '{date_str}'. Use YYYY-MM-DD (e.g., 2025-12-01)"
        ) from None


def extract_spreadsheet_id(value: str) -> str:
    """Extract spreadsheet ID from URL or return as-is if already an ID.

    Args:
        value: Either a full Google Sheets URL or just the spreadsheet ID.

    Returns:
        The extracted spreadsheet ID.

    Raises:
        argparse.ArgumentTypeError: If unable to extract ID from URL.
    """
    # If it looks like a URL, extract the ID
    if "docs.google.com" in value or "spreadsheets" in value:
        # Pattern: /d/{spreadsheet_id}/
        match = re.search(r"/d/([a-zA-Z0-9-_]+)", value)
        if match:
            return match.group(1)
        raise argparse.ArgumentTypeError(
            f"Could not extract spreadsheet ID from URL: {value}"
        )
    # Otherwise assume it's already an ID
    return value


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser for CLI.

    Returns:
        Configured ArgumentParser.
    """
    parser = argparse.ArgumentParser(
        prog="lazy-email",
        description="Extract job application data from Gmail and populate Google Sheets.",
        epilog="Example: lazy-email --since 2025-01-01 --spreadsheet-id YOUR_ID --sheet-name 'Applications'",
    )

    parser.add_argument(
        "--since",
        type=validate_date,
        required=True,
        help="Process emails since this date (YYYY-MM-DD format)",
    )

    parser.add_argument(
        "--until",
        type=validate_date,
        default=None,
        help="Process emails until this date (YYYY-MM-DD format, exclusive)",
    )

    parser.add_argument(
        "--spreadsheet-id",
        type=extract_spreadsheet_id,
        help="Google Sheets spreadsheet ID or full URL (can also paste the URL)",
    )

    parser.add_argument(
        "--sheet-name",
        type=str,
        default=None,
        help="Name of the application tracker tab to write to (default: Applications)",
    )

    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Ollama model to use (default: qwen2.5:3b)",
    )

    parser.add_argument(
        "--max-emails",
        type=int,
        default=None,
        help="Maximum number of emails to process (default: unlimited)",
    )

    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset processing state and the application database, then start fresh",
    )
    parser.add_argument(
        "--rules-only",
        action="store_true",
        help="Use deterministic rules only; never call the local LLM",
    )

    parser.add_argument(
        "--apps-db",
        type=Path,
        default=None,
        help="Path to the SQLite application/event store (default: applications.sqlite)",
    )


    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview extracted data without writing to Google Sheets",
    )

    parser.add_argument(
        "--legacy-output",
        action="store_true",
        help="Use the previous print-based output instead of progress bars",
    )

    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    return parser


def print_banner() -> None:
    """Print application banner."""
    print("\n" + "=" * 60)
    print("  📧 Lazy Email to Spreadsheet")
    print("  Extract job applications from Gmail → Google Sheets")
    print("=" * 60 + "\n")


def print_step(step: int, total: int, message: str) -> None:
    """Print a step progress message.

    Args:
        step: Current step number.
        total: Total number of steps.
        message: Step description.
    """
    print(f"\n[{step}/{total}] {message}")
    print("-" * 50)


def check_ollama_running() -> bool:
    """Check if Ollama server is running.

    Returns:
        True if Ollama is responding, False otherwise.
    """
    import urllib.error
    import urllib.request

    settings = get_settings()
    try:
        req = urllib.request.Request(f"{settings.ollama_host}/api/tags")
        with urllib.request.urlopen(req, timeout=2) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, ConnectionRefusedError):
        return False


def start_ollama(reporter: ProgressReporter | None = None) -> bool:
    """Start Ollama server in the background.

    Returns:
        True if Ollama started successfully, False otherwise.
    """
    reporter = reporter or ProgressReporter.legacy()
    if reporter.uses_legacy_output:
        print("  Starting Ollama...", end=" ", flush=True)
        try:
            # Start ollama serve in background
            subprocess.Popen(
                ["ollama", "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            # Wait for it to be ready
            for _ in range(10):  # Wait up to 5 seconds
                time.sleep(0.5)
                if check_ollama_running():
                    print("✓")
                    return True
            print("✗ (timeout)")
            return False
        except FileNotFoundError:
            print("✗")
            print("\n  Ollama is not installed. Please install it from https://ollama.ai")
            return False
        except Exception as e:
            print(f"✗ ({e})")
            return False

    try:
        with reporter.status("Starting Ollama"):
            subprocess.Popen(
                ["ollama", "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            for _ in range(10):  # Wait up to 5 seconds
                time.sleep(0.5)
                if check_ollama_running():
                    reporter.success("Ollama started")
                    return True
        reporter.failure("Ollama start timed out")
        return False
    except FileNotFoundError:
        reporter.failure("Ollama is not installed")
        print("\n  Ollama is not installed. Please install it from https://ollama.ai")
        return False
    except Exception as e:
        reporter.failure(f"Could not start Ollama ({e})")
        return False


def prompt_start_ollama(reporter: ProgressReporter | None = None) -> bool:
    """Prompt user to start Ollama if not running.

    Returns:
        True if Ollama is running (or was started), False otherwise.
    """
    if check_ollama_running():
        return True

    print("  ⚠ Ollama is not running.")
    response = input("  Start Ollama automatically? (y/n): ").strip().lower()

    if response in ("y", "yes"):
        return start_ollama(reporter)
    else:
        print("  Please start Ollama manually with: ollama serve")
        return False


def check_prerequisites(
    _state_manager: StateManager,
    dry_run: bool = False,
    reporter: ProgressReporter | None = None,
    rules_only: bool = False,
) -> bool:
    """Check all prerequisites are met before processing.

    Args:
        state_manager: StateManager for resume detection.
        dry_run: If True, skip Google Sheets connection check.
        reporter: Progress reporter controlling modern vs legacy output.
        rules_only: If True, skip Ollama/LLM checks entirely.

    Returns:
        True if all prerequisites pass, False otherwise.
    """
    reporter = reporter or ProgressReporter.legacy()

    if reporter.uses_legacy_output:
        print_step(1, 4, "Checking prerequisites...")

        # Check Google authentication
        print("  • Verifying Google authentication...", end=" ", flush=True)
        try:
            get_credentials()
            print("✓")
        except AuthenticationError as e:
            print("✗")
            print(f"\n{e}")
            return False

        # Verify Gmail access
        print("  • Testing Gmail access...", end=" ", flush=True)
        if verify_authentication():
            print("✓")
        else:
            print("✗")
            print("\nFailed to verify Gmail access. Please re-authenticate.")
            return False

        # Check Sheets connection (skip in dry-run mode)
        if dry_run:
            print("  • Skipping Google Sheets check (dry-run mode)")
        else:
            print("  • Verifying Google Sheets access...", end=" ", flush=True)
            try:
                sheets_client = SheetsClient()
                if sheets_client.verify_connection():
                    pass  # Message already printed by verify_connection
                else:
                    return False
            except SheetsClientError as e:
                print("✗")
                print(f"\nSheets error: {e}")
                return False

        if rules_only:
            print("  • Rules-only mode: skipping Ollama checks")
            return True

        # Check Ollama is running (with auto-start prompt)
        print("  • Checking Ollama...", end=" ", flush=True)
        if check_ollama_running():
            print("✓ (running)")
        else:
            print("")  # newline before prompt
            if not prompt_start_ollama(reporter):
                return False

        # Check LLM model
        print("  • Verifying LLM model...", end=" ", flush=True)
        try:
            extractor = JobApplicationExtractor()
            if extractor.verify_connection():
                print("✓")
            else:
                return False
        except LLMExtractorError as e:
            print("✗")
            print(f"\nLLM error: {e}")
            return False

        return True

    reporter.step(1, 4, "Checking prerequisites...")

    try:
        with reporter.status("Verifying Google authentication"):
            get_credentials()
        reporter.success("Google authentication verified")
    except AuthenticationError as e:
        reporter.failure("Google authentication failed")
        print(f"\n{e}")
        return False

    with reporter.status("Testing Gmail access"):
        gmail_ok = verify_authentication()
    if gmail_ok:
        reporter.success("Gmail access verified")
    else:
        reporter.failure("Failed to verify Gmail access")
        print("\nFailed to verify Gmail access. Please re-authenticate.")
        return False

    if dry_run:
        reporter.message("  • Skipping Google Sheets check (dry-run mode)")
    else:
        try:
            with reporter.status("Verifying Google Sheets access"):
                sheets_client = SheetsClient()
                sheets_ok = sheets_client.verify_connection()
            if not sheets_ok:
                return False
            reporter.success("Google Sheets access verified")
        except SheetsClientError as e:
            reporter.failure("Google Sheets access failed")
            print(f"\nSheets error: {e}")
            return False

    if rules_only:
        reporter.message("  • Rules-only mode: skipping Ollama checks")
        return True

    with reporter.status("Checking Ollama"):
        ollama_running = check_ollama_running()
    if ollama_running:
        reporter.success("Ollama is running")
    elif not prompt_start_ollama(reporter):
        return False

    try:
        with reporter.status("Verifying LLM model"):
            extractor = JobApplicationExtractor()
            model_ok = extractor.verify_connection()
        if model_ok:
            reporter.success("LLM model verified")
        else:
            return False
    except LLMExtractorError as e:
        reporter.failure("LLM model verification failed")
        print(f"\nLLM error: {e}")
        return False

    return True

def handle_resume_prompt(state_manager: StateManager, since_date: str) -> tuple[bool, bool]:
    """Handle resume prompt for previous session.

    Args:
        state_manager: StateManager with loaded state.
        since_date: The --since date from current invocation.

    Returns:
        ``(proceed, fresh_start)``. ``proceed`` is False to abort. ``fresh_start``
        is True when the user opted to reset, so the application database is
        cleared alongside the JSON state.
    """
    if not state_manager.has_previous_session():
        return True, False

    # Check if since_date matches
    if state_manager.state.since_date and state_manager.state.since_date != since_date:
        print(f"\n⚠ Previous session used --since {state_manager.state.since_date}")
        print(f"  Current command uses --since {since_date}")
        print("\nOptions:")
        print("  1. Continue with current date (previous progress will be kept)")
        print("  2. Reset and start fresh with new date")
        print("  3. Abort")

        while True:
            choice = input("\nChoice (1/2/3): ").strip()
            if choice == "1":
                state_manager.set_since_date(since_date)
                return True, False
            elif choice == "2":
                state_manager.reset()
                state_manager.set_since_date(since_date)
                return True, True
            elif choice == "3":
                return False, False
            print("Invalid choice. Please enter 1, 2, or 3.")

    # Same date - offer to resume
    prompt = state_manager.get_resume_prompt()
    print(prompt, end="", flush=True)

    while True:
        response = input().strip().lower()
        if response in ("y", "yes"):
            print("✓ Resuming previous session")
            return True, False
        elif response in ("n", "no"):
            print("Starting fresh...")
            state_manager.reset()
            state_manager.set_since_date(since_date)
            return True, True
        print("Please enter 'y' or 'n': ", end="", flush=True)


def _preview_applications(applications: list[Application], reviewer: str = "  ") -> None:
    """Print the current application projections without touching any client."""
    if not applications:
        print(f"{reviewer}No applications recognized by the tracker.")
        return
    print(f"\n{reviewer}{'#':<4} {'Company':<30} {'Role':<32} {'Status':<18} Applied")
    print(f"{reviewer}{'─' * 4} {'─' * 30} {'─' * 32} {'─' * 18} {'─' * 10}")
    for i, app in enumerate(applications, 1):
        company = app.company[:28] + ".." if len(app.company) > 30 else app.company
        role = (app.role or "")[:30] + ".." if len(app.role or "") > 32 else (app.role or "")
        applied = app.date_applied.strftime("%Y-%m-%d") if app.date_applied else ""
        print(f"{reviewer}{i:<4} {company:<30} {role:<32} {app.current_status.value:<18} {applied}")
    print(f"\n{reviewer}Total: {len(applications)} applications")


def process_emails(
    gmail_client: GmailClient,
    extractor: JobApplicationExtractor,
    sheets_client: SheetsClient | None,
    state_manager: StateManager,
    store: ApplicationStore,
    since_date: str,
    until_date: str | None,
    max_emails: int | None,
    dry_run: bool = False,
    reporter: ProgressReporter | None = None,
) -> bool:
    """Fetch emails, extract decisions, ingest them, and sync the tracker.

    The SQLite store is the source of truth; the spreadsheet is a projection
    that can be retried on a later run without losing any events.

    Args:
        gmail_client: Gmail API client.
        extractor: Rule-first extractor (optional local LLM fallback).
        sheets_client: Sheets API client (None in dry-run mode).
        state_manager: State manager for resume tracking.
        store: Durable application/event store (memory-backed in dry-run).
        since_date: Start date filter for emails (inclusive).
        until_date: End date filter for emails (exclusive).
        max_emails: Maximum emails to process.
        dry_run: If True, preview only and persist nothing.
        reporter: Progress reporter controlling modern vs legacy output.

    Returns:
        False when fetching or syncing failed and the spreadsheet is out of date.
    """
    reporter = reporter or ProgressReporter.legacy()
    use_legacy_output = reporter.uses_legacy_output or dry_run

    date_range = f"since {since_date}"
    if until_date:
        date_range += f" until {until_date}"

    if use_legacy_output:
        print_step(2, 4, f"Fetching emails {date_range}...")
    else:
        reporter.step(2, 4, f"Fetching emails {date_range}...")

    # Fetch emails
    try:
        if use_legacy_output:
            emails = gmail_client.fetch_messages(
                since_date=since_date,
                until_date=until_date,
                max_results=max_emails,
            )
        else:
            with reporter.status("Fetching emails from Gmail"):
                emails = gmail_client.fetch_messages(
                    since_date=since_date,
                    until_date=until_date,
                    max_results=max_emails,
                )
        # Replies need the conversation they answer to be ingested first.
        emails.sort(key=lambda email: (email.received_at, email.message_id))
        print(f"  Found {len(emails)} emails in Primary, Updates, and Sent")
    except GmailClientError as e:
        print(f"  ✗ Failed to fetch emails: {e}")
        return False

    if not emails:
        print("  No emails to process.")
        emails_to_process = []
    elif dry_run:
        emails_to_process = emails
        print("  Processing all emails (dry-run ignores state)...")
    else:
        emails_to_process = [e for e in emails if not store.is_processed(e.message_id)]

        skipped = len(emails) - len(emails_to_process)
        if skipped > 0:
            print(f"  Skipping {skipped} already processed emails")

        if not emails_to_process:
            print("  All emails already processed.")

    if emails_to_process:
        print(f"  Processing {len(emails_to_process)} new emails...")

    if use_legacy_output:
        print_step(3, 4, "Extracting job application data...")
    else:
        reporter.step(3, 4, "Extracting job application data...")

    # Extract and ingest each email; the store commits before state marking.
    ingested = 0
    failed: list[str] = []
    email_iterator = enumerate(emails_to_process, 1)
    if not use_legacy_output:
        email_iterator = enumerate(
            reporter.track(
                emails_to_process,
                description="Classifying recruiting emails",
                total=len(emails_to_process),
            ),
            1,
        )

    for i, email in email_iterator:
        if use_legacy_output:
            print(f"  [{i}/{len(emails_to_process)}] Processing...", end=" ", flush=True)

        try:
            try:
                decision = extractor.extract_from_email(
                    email, store.context(email.thread_id)
                )
            except LLMExtractorError as exc:
                # One retry for a transient service failure; never mark on error.
                logger.warning(
                    "Extraction failed for %s; retrying once: %s", email.message_id, exc
                )
                decision = extractor.extract_from_email(email, store.context(email.thread_id))
        except LLMExtractorError as exc:
            failed.append(email.message_id)
            if use_legacy_output:
                print(f"✗ Extraction failed: {exc}")
            else:
                reporter.failure(f"Extraction failed for {email.message_id}")
            continue

        application_id = store.ingest(email, decision)
        ingested += 1

        # Only after the durable ingest may the message count as processed.
        if not dry_run:
            state_manager.mark_processed(email.message_id)

        if use_legacy_output:
            event = decision.event
            if event is not None:
                label = event.employer or event.role or event.event_type.value
                suffix = f" -> {application_id[:8]}" if application_id else " (review)"
            else:
                label = decision.classification.email_type.value
                suffix = ""
            print(f"✓ {label}{suffix}")

    if not use_legacy_output:
        reporter.success(f"Ingested {ingested} email decisions")
    if failed:
        print(
            f"  ⚠ {len(failed)} email(s) stayed unprocessed (transient LLM errors); "
            "rerun to retry"
        )

    if use_legacy_output:
        print_step(4, 4, "Writing to Google Sheets..." if not dry_run else "Preview (dry-run)...")
    else:
        reporter.step(4, 4, "Writing to Google Sheets...")

    applications = store.applications()

    # Dry-run: print preview table and return without writing anything.
    if dry_run:
        _preview_applications(applications)
        reviews = store.reviews()
        if reviews:
            print(f"  {len(reviews)} email(s) flagged for review")
        print("  (No data was written to Google Sheets)")
        return True

    # Sync the projection. A failed sync never rolls back ingested events;
    # the next run re-projects the same state without duplicating rows.
    synced = True
    if sheets_client is not None:
        try:
            if use_legacy_output:
                sync_result = sheets_client.sync_applications(applications)
            else:
                with reporter.status("Syncing application tracker"):
                    sync_result = sheets_client.sync_applications(applications)
            state_manager.mark_written(sync_result["appended"])
            print(
                f"  ✓ Tracker synced: {sync_result['appended']} appended, "
                f"{sync_result['updated']} updated, {sync_result['unchanged']} unchanged"
            )
            if sync_result.get("orphaned"):
                print(
                    f"    ⚠ {sync_result['orphaned']} tracker row(s) are not in the "
                    "local store; left untouched for review"
                )
        except SheetsClientError as e:
            synced = False
            print(f"  ✗ Failed to sync tracker: {e}")
            print("    Events are persisted; the next run will retry the projection.")

    # Final save (skip in dry-run so the same emails can be re-processed)
    if not dry_run:
        state_manager.save()
    return synced


def _handle_login_command(args: list[str]) -> int:
    """Handle ``lazy-email login [--reauth]``."""
    import argparse as _ap

    parser = _ap.ArgumentParser(prog="lazy-email login")
    parser.add_argument(
        "--reauth",
        action="store_true",
        help="Force re-authentication even if already logged in",
    )
    parsed = parser.parse_args(args)

    try:
        from lazy_email.auth.google_auth import run_login_flow

        run_login_flow(reauth=parsed.reauth)
        return 0
    except Exception as e:
        print(f"✗ Login failed: {e}")
        return 1


def _handle_setup_command(_args: list[str]) -> int:
    """Handle ``lazy-email setup``."""
    from lazy_email.setup_wizard import run_setup_wizard

    return run_setup_wizard()


def main() -> int:
    """Main entry point for CLI.

    Returns:
        Exit code (0 for success, 1 for error).
    """
    # Detect subcommands before full argparse to preserve backward compat
    if len(sys.argv) >= 2 and sys.argv[1] == "login":
        return _handle_login_command(sys.argv[2:])
    if len(sys.argv) >= 2 and sys.argv[1] == "setup":
        return _handle_setup_command(sys.argv[2:])
    if len(sys.argv) >= 2 and sys.argv[1] == "evaluate":
        from lazy_email.evaluation.__main__ import main as evaluation_main

        return evaluation_main(sys.argv[2:])

    parser = create_parser()
    args = parser.parse_args()

    # Configure logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    reporter = create_progress_reporter(
        legacy_output=args.legacy_output,
        dry_run=args.dry_run,
    )

    print_banner()

    # Get current settings and check for spreadsheet ID
    settings = get_settings()
    spreadsheet_id = args.spreadsheet_id or settings.spreadsheet_id

    # Prompt for spreadsheet ID if not provided (skip in dry-run mode)
    if not spreadsheet_id and not args.dry_run:
        print("📋 No spreadsheet ID configured.")
        print("   Paste your Google Sheets URL or spreadsheet ID below.")
        print("   (The ID is the long string in the URL between /d/ and /edit)\n")
        while True:
            user_input = input("Spreadsheet URL or ID: ").strip()
            if user_input:
                try:
                    spreadsheet_id = extract_spreadsheet_id(user_input)
                    print(f"   ✓ Using spreadsheet ID: {spreadsheet_id}\n")
                    break
                except argparse.ArgumentTypeError as e:
                    print(f"   ✗ {e}")
            else:
                print("   Please enter a valid spreadsheet URL or ID.")

    # Apply CLI overrides to settings. The application tracker deliberately
    # defaults to its own tab so the legacy sheet is never rewritten.
    update_settings(
        spreadsheet_id=spreadsheet_id,
        sheet_name=args.sheet_name or DEFAULT_TRACKER_SHEET,
        ollama_model=args.model,
        application_db_path=args.apps_db,
    )
    settings = get_settings()

    # Initialize state manager
    state_manager = StateManager()
    state_manager.load()

    # Set up signal handlers for graceful exit
    setup_signal_handlers(state_manager)

    # Handle --reset flag
    fresh_start = args.reset
    if args.reset:
        print("Resetting processing state and application database...")
        state_manager.reset()
        print("✓ State reset complete\n")

    # Set since date
    state_manager.set_since_date(args.since)

    # Handle resume prompt (skip in dry-run mode)
    if not args.dry_run:
        proceed, prompted_fresh = handle_resume_prompt(state_manager, args.since)
        if not proceed:
            print("Aborted.")
            return 0
        fresh_start = fresh_start or prompted_fresh

    if args.dry_run:
        print("Dry-run mode: results will be previewed, nothing written to Sheets\n")

    # Check prerequisites
    if not check_prerequisites(
        state_manager,
        dry_run=args.dry_run,
        reporter=reporter,
        rules_only=args.rules_only,
    ):
        print("\n✗ Prerequisites check failed. Please fix the issues above.")
        return 1

    # Initialize clients. Dry-run uses an in-memory store so nothing persists.
    store: ApplicationStore | None = None
    try:
        gmail_client = GmailClient()
        extractor = JobApplicationExtractor(rules_only=args.rules_only)
        sheets_client = None if args.dry_run else SheetsClient()
        store = ApplicationStore(":memory:" if args.dry_run else settings.application_db_path)
        if fresh_start:
            store.reset()
            print("✓ Application database reset\n")
    except Exception as e:
        print(f"\n✗ Failed to initialize: {e}")
        return 1

    # Process emails
    try:
        synced = process_emails(
            gmail_client=gmail_client,
            extractor=extractor,
            sheets_client=sheets_client,
            state_manager=state_manager,
            store=store,
            since_date=args.since,
            until_date=args.until,
            max_emails=args.max_emails,
            dry_run=args.dry_run,
            reporter=reporter,
        )
    except Exception as e:
        logger.exception("Unexpected error during processing")
        print(f"\n✗ Error: {e}")
        state_manager.save()
        return 1
    finally:
        if store is not None:
            store.close()

    if not synced:
        print("\n✗ The spreadsheet was NOT updated. See the error above.")
        return 1

    # Print summary
    print("\n" + "=" * 60)
    print("  ✓ Processing complete!")
    print("=" * 60)
    if not args.dry_run:
        print(f"\n{state_manager.get_progress_summary()}")

    # Rename spreadsheet with current date (skip in dry-run mode)
    if not args.dry_run:
        try:
            if reporter.uses_legacy_output:
                sheets_client.rename_spreadsheet()
            else:
                with reporter.status("Renaming spreadsheet"):
                    sheets_client.rename_spreadsheet()
            print("\n✓ Spreadsheet renamed with today's date.")
        except Exception as e:
            logger.warning(f"Could not rename spreadsheet: {e}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
