"""When the AI service fails, the app must say so. It must never invent resume details."""
import io
from types import SimpleNamespace

import pytest
from docx import Document
from fastapi.testclient import TestClient

from backend.api.auth import get_current_user
from backend.database import supabase_db
from backend.main import app
from backend.services import groq_parser
from backend.utils.file_utils import AIServiceError

PARSERS = [groq_parser.parse_resume, groq_parser.parse_job_description]


def _fake_groq(monkeypatch, reply):
    """Replace the Groq call with `reply`: a string to return or an exception to raise."""
    def call(*_args):
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(groq_parser, "_get_client", lambda: None)
    monkeypatch.setattr(groq_parser, "_call_groq", call)


@pytest.mark.parametrize("parse", PARSERS)
def test_missing_key_raises(monkeypatch, parse):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(AIServiceError):
        parse("Some text")


@pytest.mark.parametrize("parse", PARSERS)
@pytest.mark.parametrize("reply", [RuntimeError("secret internal reason"), "not json", "[]"])
def test_failed_or_unreadable_reply_raises(monkeypatch, parse, reply):
    _fake_groq(monkeypatch, reply)
    with pytest.raises(AIServiceError) as error:
        parse("Some text")
    assert "secret internal reason" not in error.value.user_message


def test_good_reply_is_kept_and_missing_fields_stay_empty(monkeypatch):
    _fake_groq(monkeypatch, '{"name": "Asha", "skills": ["Python"]}')
    result = groq_parser.parse_resume("Asha, Python")
    assert result["name"] == "Asha"
    assert result["skills"] == ["Python"]
    assert result["experience"] == []
    assert result["projects"] == []


def test_api_returns_503_and_saves_nothing(monkeypatch):
    _fake_groq(monkeypatch, RuntimeError("secret internal reason"))
    saved = []

    async def save(*args):
        saved.append(args)

    monkeypatch.setattr(supabase_db, "save_analysis", save)
    monkeypatch.setitem(app.dependency_overrides, get_current_user, lambda: "test-user")
    monkeypatch.setattr(app, "state", SimpleNamespace(nlp=None, embedder=None))

    document = Document()
    document.add_paragraph("Asha Example. Student with Python projects and a degree in computer science. " * 5)
    file = io.BytesIO()
    document.save(file)

    response = TestClient(app).post(
        "/api/v1/analyze-resume",
        files={"resume": ("resume.docx", file.getvalue(),
                          "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )

    assert response.status_code == 503
    assert response.json() == {"detail": groq_parser.AI_UNAVAILABLE_MESSAGE.format(document="resume")}
    assert saved == []
