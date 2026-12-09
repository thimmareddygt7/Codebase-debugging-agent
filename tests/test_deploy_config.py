"""Guards against configuration mistakes that were found in review."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _text(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def test_public_deploy_script_keeps_command_execution_off():
    script = _text("scripts/deploy_aws.sh")
    assert "ENABLE_COMMAND_EXECUTION=true" not in script
    assert "ENABLE_COMMAND_EXECUTION=false" in script


def test_deploy_script_uses_unix_line_endings():
    assert b"\r" not in (ROOT / "scripts/deploy_aws.sh").read_bytes(), "CRLF breaks bash on Linux"


def test_canned_chat_answers_are_labelled_as_built_in():
    page = _text("app/static/index.html")
    assert "Built-in answer" in page and "**Codebase Debugging Agent**" not in page
