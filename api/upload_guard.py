"""Every file is what it says before anything reads it (A10 part B; ported from UC-108's core/upload_guard.py, same
limits). PDF: it opens, isn't password-protected, has 1 to MAX_PAGES pages. Word (.docx): a real Word package
(word/document.xml), at most MAX_ENTRIES parts and MAX_UNPACKED bytes once unpacked, and no wild unpack ratio (a small
file that unpacks to gigabytes stops here). Anything else isn't a file the reader takes. ValueError with a message
for the person otherwise; the API answers 422 and nothing runs."""
import io
import zipfile

MAX_PAGES = 2000
MAX_ENTRIES = 5000
MAX_UNPACKED = 300 * 1024 * 1024
MAX_RATIO = 200                                  # unpacked / packed: Word files are ~3-20, bombs thousands


def check(data: bytes, file_name: str, label: str) -> str:
    """The file's type ('pdf' or 'docx') once it passes; ValueError naming the document otherwise."""
    from processor.documents import file_type
    name = file_name or label
    kind = file_type(data, file_name)
    if kind == "pdf":
        _pdf(data, name)
    elif kind == "docx":
        _docx(data, name)
    else:
        raise ValueError(f"{name}: only PDF and Word (.docx) files")
    return kind


def _pdf(data: bytes, name: str) -> None:
    import pymupdf
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception:
        raise ValueError(f"{name} is a damaged PDF that can't be opened")
    try:
        if doc.needs_pass:
            raise ValueError(f"{name} is password-protected; upload it without the password")
        if doc.page_count == 0:
            raise ValueError(f"{name} has no pages")
        if doc.page_count > MAX_PAGES:
            raise ValueError(f"{name} has {doc.page_count} pages; at most {MAX_PAGES}")
    finally:
        doc.close()


def _docx(data: bytes, name: str) -> None:
    try:
        infos = zipfile.ZipFile(io.BytesIO(data)).infolist()
    except zipfile.BadZipFile:
        raise ValueError(f"{name} is a damaged Word file")
    if not any(i.filename == "word/document.xml" for i in infos):
        raise ValueError(f"{name} is not a Word document (no word/document.xml)")
    if len(infos) > MAX_ENTRIES:
        raise ValueError(f"{name} has too many parts")
    unpacked = sum(i.file_size for i in infos)
    if unpacked > MAX_UNPACKED or unpacked > MAX_RATIO * max(len(data), 1) and unpacked > 50 * 1024 * 1024:
        raise ValueError(f"{name} unpacks to {unpacked // 1048576} MB; that is not a normal Word file")
