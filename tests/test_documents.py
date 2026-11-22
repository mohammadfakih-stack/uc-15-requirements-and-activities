"""The document shape callers send (processor/documents.py, CHG-022 stage A)."""
import pytest

from processor.documents import file_type, normalize

PDF = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n1 0 obj"
DOCX = b"PK\x03\x04\x14\x00\x06\x00rest-of-zip"
HTML = b"\n<!DOCTYPE html PUBLIC \"-//W3C//DTD XHTML 1.0 Transitional//EN\">"


def test_text_only_documents_are_unchanged_apart_from_the_new_keys():
    out = normalize([{"source_document": "main_body", "text": "Article 1. A bank shall."}])
    assert out == [{"source_document": "main_body", "text": "Article 1. A bank shall.", "file": None,
                    "file_type": None}]


def test_missing_label_becomes_main_body():
    assert normalize([{"text": "x"}])[0]["source_document"] == "main_body"


def test_file_as_bytes_is_typed_from_its_first_bytes():
    assert normalize([{"text": "x", "file": PDF}])[0]["file_type"] == "pdf"
    assert normalize([{"text": "x", "file": DOCX, "file_name": "rules.docx"}])[0]["file_type"] == "docx"


def test_a_zip_without_a_word_name_is_not_taken():
    doc = normalize([{"text": "x", "file": DOCX, "file_name": "bundle.zip"}])[0]
    assert doc["file"] is None and doc["file_type"] is None


def test_a_web_page_saved_as_pdf_is_dropped_and_the_text_kept(tmp_path):
    fake = tmp_path / "act.pdf"
    fake.write_bytes(HTML)
    doc = normalize([{"source_document": "a", "text": "kept", "file": str(fake)}])[0]
    assert doc["file"] is None and doc["file_type"] is None and doc["text"] == "kept"


def test_file_as_path(tmp_path):
    real = tmp_path / "act_real.pdf"
    real.write_bytes(PDF)
    doc = normalize([{"text": "x", "file": real}])[0]          # a pathlib.Path works too
    assert doc["file_type"] == "pdf" and doc["file"] == real
    assert file_type(str(real)) == "pdf"


def test_missing_path_is_dropped_not_raised(tmp_path):
    doc = normalize([{"text": "x", "file": str(tmp_path / "nowhere.pdf")}])[0]
    assert doc["file"] is None and doc["file_type"] is None


def test_html_is_kept_as_sent():
    doc = normalize([{"text": "x", "html": "<h2>Article 1</h2><p>A bank shall.</p>"}])[0]
    assert doc["html"] == "<h2>Article 1</h2><p>A bank shall.</p>"


@pytest.mark.parametrize("doc, field", [
    ({"text": 5}, "text"),
    ({"text": "x", "html": b"<p>"}, "html"),
    ({"text": "x", "file": 3.2}, "file"),
    ({"text": "x", "file": PDF, "file_name": 7}, "file_name"),
])
def test_wrong_value_types_raise(doc, field):
    with pytest.raises(ValueError, match=field):
        normalize([doc])


def test_a_non_dict_document_raises():
    with pytest.raises(ValueError, match="documents\\[0\\]"):
        normalize(["just a string"])
