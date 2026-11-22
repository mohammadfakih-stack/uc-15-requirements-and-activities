from dataclasses import dataclass
from typing import Optional

@dataclass
class Block:
    text: str
    page: Optional[int]
    order: int
    # visual signals (PDF; DOCX runs can fill these too)
    font_size: Optional[float] = None
    is_bold: Optional[bool] = None
    x0: Optional[float] = None        # left edge -> indentation
    y0: Optional[float] = None        # top edge -> spacing, header/footer detection
    x1: Optional[float] = None        # right edge
    y1: Optional[float] = None        # bottom edge
    # DOCX signals (filled later by the DOCX reader)
    style_name: Optional[str] = None
    outline_lvl: Optional[int] = None
    num_id: Optional[int] = None
    ilvl: Optional[int] = None
    source_idx: Optional[int] = None  # which Word paragraph this came from
    table_id: Optional[int] = None    # which table (None = not in a table)
    row: Optional[int] = None
    col: Optional[int] = None
    # filled by later layers
    role: Optional[str] = None    # "heading" / "item" / "body" / "noise"
    noise_reason: Optional[str] = None
    item_level: Optional[int] = None
    item_label: Optional[str] = None  # "SDM-01", "b", "iii", "-"
    level: Optional[int] = None
    level_source: Optional[str] = None  # "native" / "regex" / "font" / "llm"
    number_image: bool = False          # PDF: row starts after a small text-shaped image (number drawn as picture)
    number: Optional[str] = None        # inferred clause number for such rows, e.g. "4.4.1"
    shares_row: bool = False
    column: Optional[int] = None        # PDF two-column page: 0 left / 1 right (None = normal page)
    rich: Optional[str] = None
    image: Optional[bytes] = None
    image_ext: Optional[str] = None
    image_key: Optional[str] = None
    image_text: Optional[str] = None
    ocr: bool = False
    image_hidden: bool = False
    cell_style: Optional[dict] = None   # table cell: {'bg', 'color', 'rowspan', 'colspan'} (only what differs)          # a table picture shown as the table rebuilt from it: picture kept, not shown                   # text read by OCR from a scanned page (sizes measured from pixels)  # OCR text of a picture that isn't a table (diagram, banner): searchable, not shown
