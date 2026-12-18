import pytest

from backend.knowledge import Knowledge, extract_text


@pytest.fixture
def knowledge(tmp_path):
    store = Knowledge(tmp_path / "qdrant")
    yield store
    store.client.close()


@pytest.mark.parametrize("name", ["notes.txt", "notes.md", "NOTES.MD"])
def test_text_and_markdown_are_extracted(name):
    assert extract_text(name, "# Fees\nINR 500".encode()) == "# Fees\nINR 500"


def test_unsupported_file_is_rejected():
    with pytest.raises(ValueError, match="Markdown"):
        extract_text("notes.docx", b"content")


def test_same_document_is_indexed_once(knowledge):
    first = knowledge.ingest("shop", "a.txt", "Refunds take seven days.")
    assert knowledge.ingest("shop", "b.txt", "Refunds take seven days.") == first
    assert [item["chunks"] for item in knowledge.documents("shop")] == [1]


def test_long_document_is_split_and_searchable(knowledge):
    filler = "General information about opening hours. " * 60
    knowledge.ingest("shop", "long.txt", filler + "\n\nZebra vouchers expire on Sunday.")
    assert knowledge.documents("shop")[0]["chunks"] > 1
    assert "Zebra" in knowledge.search("shop", "When do zebra vouchers expire?")[0]["text"]


def test_empty_document_is_rejected(knowledge):
    with pytest.raises(ValueError):
        knowledge.ingest("shop", "empty.txt", "   ")


def test_search_stays_inside_the_tenant(knowledge):
    knowledge.ingest("shop", "a.txt", "Zebra vouchers expire on Sunday.")
    assert knowledge.search("other", "zebra vouchers") == []
