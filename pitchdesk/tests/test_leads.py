import csv
import io

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from backend.api import save_lead
from backend.main import create_app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "test-token")
    monkeypatch.setenv("MOCK_AI_MODE", "true")
    with TestClient(create_app(tmp_path), headers={"Authorization": "Bearer test-token"}) as value:
        yield value


def add(client, business, **profile):
    with Session(client.app.state.engine) as db:
        save_lead(db, business, profile)
        db.commit()


def test_export_lists_own_leads_by_score(client):
    add(client, "edunext", email="low@example.org")
    add(client, "edunext", email="high@example.org", name="Maya", need="Python, SQL")
    add(client, "urbanhomes", email="other@example.org")
    response = client.get("/api/edunext/leads.csv")
    assert response.headers["content-type"].startswith("text/csv")
    rows = list(csv.DictReader(io.StringIO(response.text)))
    assert [row["email"] for row in rows] == ["high@example.org", "low@example.org"]
    assert rows[0]["need"] == "Python, SQL" and rows[0]["score"] == "60"


def test_export_neutralises_spreadsheet_formulas(client):
    add(client, "edunext", email="x@example.org", name="=1+1")
    rows = list(csv.DictReader(io.StringIO(client.get("/api/edunext/leads.csv").text)))
    assert rows[0]["name"] == "'=1+1"


def test_export_requires_a_token(client):
    assert client.get("/api/edunext/leads.csv", headers={"Authorization": ""}).status_code == 401


def test_lead_status_update_is_validated(client):
    add(client, "edunext", email="a@example.org")
    lead = client.get("/api/edunext/records").json()["leads"][0]["id"]
    assert client.patch(f"/api/edunext/leads/{lead}", json={"status": "contacted"}).json()["status"] == "contacted"
    assert client.patch(f"/api/edunext/leads/{lead}", json={"status": "unknown"}).status_code == 422
    assert client.patch(f"/api/urbanhomes/leads/{lead}", json={"status": "lost"}).status_code == 404
