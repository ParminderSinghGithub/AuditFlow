"""Unit tests for genuine job filtering and official career site routing."""

from job_applier.discovery.router import route_application_target
from job_applier.discovery.sources import is_genuine_posting, is_relevant_role
from job_applier.graph.nodes import detect_required_task


def test_role_and_scam_filters() -> None:
    assert is_relevant_role("Applied AI Engineer Intern", role_level="intern")
    assert is_relevant_role("SDE Intern - Backend", role_level="intern")
    assert not is_relevant_role("Applied AI Engineer", role_level="intern")
    assert is_relevant_role("Applied AI Engineer", role_level="fulltime")
    assert not is_relevant_role("HR Business Partner", role_level="all")

    # Rejects Internshala by default
    ok, _ = is_genuine_posting("ML Intern", "Build models", "https://internshala.com/job/1", "internshala")
    assert not ok

    # Rejects AI tutor / data-labeling traps and registration fee scams
    ok2, _ = is_genuine_posting("AI Trainer - Freelance", "Data annotation task", "https://example.com")
    assert not ok2
    ok3, _ = is_genuine_posting("SDE Intern", "Pay registration fee of 500", "https://example.com")
    assert not ok3

    # Accepts genuine posting
    ok4, _ = is_genuine_posting(
        "AI/ML Engineer", "Build PyTorch and FastAPI inference services", "https://jobs.lever.co/acme/123"
    )
    assert ok4


def test_official_career_site_router() -> None:
    # Explicit Google Form overrides default
    r1 = route_application_target(
        "https://linkedin.com/posts/founder-hiring",
        "Apply here: https://forms.gle/abc123XYZ",
    )
    assert r1.routing_type == "google_form"
    assert r1.apply_url == "https://forms.gle/abc123XYZ"

    # LinkedIn post containing Greenhouse ATS link routes to official ATS
    r2 = route_application_target(
        "https://linkedin.com/posts/cto-hiring",
        "Official link: https://boards.greenhouse.io/acme/jobs/999",
    )
    assert r2.routing_type == "official_ats"
    assert "boards.greenhouse.io/acme/jobs/999" in r2.apply_url

    # Direct email posting
    r3 = route_application_target(
        "https://linkedin.com/posts/eng-lead",
        "Send your resume to hiring@acme.ai with subject AI Engineer.",
    )
    assert r3.routing_type == "direct_email"
    assert r3.apply_url == "mailto:hiring@acme.ai"


def test_detect_required_task() -> None:
    assert detect_required_task("Please complete a take-home assignment and submit a GitHub repo.")
    assert detect_required_task("Requires an open-source PR contribution before interview.")
    assert not detect_required_task("Build distributed Python microservices with FastAPI.")
