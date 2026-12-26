"""Titles are found by how receipts state them, not by one template per employer."""

import pytest

from lazy_email.llm.titles import find_titles, strip_posting_ids


@pytest.mark.parametrize(("body", "title", "posting_id"), [
    ("We received your application for the R123456 2027 Intern\n      - Software Engineer role. We",
     "2027 Intern - Software Engineer", "R123456"),
    ("Thank you for your interest in our open position ( 01234567 Software Intern (Summer 2027) ). We",
     "Software Intern (Summer 2027)", "01234567"),
    ("Thank you for taking the time to submit your application for AI Engineering Intern - Edge "
     "(Job number: 123456789). We're glad", "AI Engineering Intern - Edge", "123456789"),
    ("your application for the following position:\n\nSoftware Engineering Internship (Summer 2027)\n\n"
     "What happens now?", "Software Engineering Internship (Summer 2027)", None),
    ("Thank you for your interest in the Software Engineer Intern, 2027 Summer U.S. position. Our team",
     "Software Engineer Intern, 2027 Summer U.S.", None),
    ("We've received your application for the Jr. Software Developer - Austin, TX position.",
     "Jr. Software Developer - Austin, TX", None),
    ("Thanks for your interest in Acme Group and for applying to our Data Analyst Intern position!",
     "Data Analyst Intern", None),
    ("Job Application: Sam Lee - RQ123456 Summer 2027 Developer Internship (C1234567) on 08/05/2026",
     "Summer 2027 Developer Internship", "RQ123456"),
])
def test_stated_titles_are_found(body: str, title: str, posting_id: str | None) -> None:
    """Posting numbers are separated from the title instead of hiding or joining it."""
    found = find_titles("Thank you for applying!", body)
    assert (found[0].title, found[0].posting_id) == (title, posting_id)


@pytest.mark.parametrize("body", [
    "If your application seems like a good fit for the position we will contact you soon.",
    "Thank you for applying for a position at Acme. This email confirms we received your resume.",
    "Thank you for your interest in Acme. Our engineers look forward to reading your application.",
])
def test_prose_without_a_title_yields_nothing(body: str) -> None:
    """An unnamed job stays unknown rather than becoming a sentence fragment."""
    assert find_titles("Thank you for applying to Acme", body) == []


def test_title_in_a_subject_segment() -> None:
    """Subjects may list the title after a dash, with the season as another segment."""
    (found,) = find_titles("[ACME] Thank you for applying -  Software Intern - Summer 2027 (Remote)", "")
    assert found.title == "Software Intern - Summer 2027 (Remote)"


def test_cleaning_twice_changes_nothing() -> None:
    """Stored titles are cleaned again on validation, so cleaning must be stable."""
    once = strip_posting_ids("R0123456 Engineering Internship - Summer 2026 (Evergreen) (Open)")
    assert once == "Engineering Internship - Summer 2026"
    assert strip_posting_ids(once) == once
