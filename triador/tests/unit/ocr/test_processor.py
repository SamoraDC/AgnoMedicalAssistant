"""Reading documents: the text a PDF already has, and the picture of a page when it has none."""

import shutil

import pymupdf
import pytest

from src.core import OCRError
from src.ocr import OCRProcessor

needs_tesseract = pytest.mark.skipif(
    shutil.which("tesseract") is None, reason="Tesseract is not installed"
)

REPORT = ["Laboratory Test Results", "Troponin: 0.5 ng/mL (High)"]


@pytest.fixture
def digital_pdf(tmp_path):
    """Two pages with real text, the way a laboratory system exports them."""
    path = tmp_path / "digital.pdf"
    with pymupdf.open() as document:
        for line in REPORT:
            document.new_page().insert_text((72, 100), line, fontsize=20)
        document.save(path)
    return path


@pytest.fixture
def scanned_pdf(digital_pdf, tmp_path):
    """The same pages as photographs, with no text inside."""
    path = tmp_path / "scanned.pdf"
    with pymupdf.open(digital_pdf) as source, pymupdf.open() as document:
        for page in source:
            picture = page.get_pixmap(dpi=200)
            document.new_page().insert_image(page.rect, pixmap=picture)
        document.save(path)
    return path


@pytest.fixture
def picture(digital_pdf, tmp_path):
    path = tmp_path / "photo.png"
    with pymupdf.open(digital_pdf) as source:
        source[1].get_pixmap(dpi=200).save(path)
    return path


def test_a_digital_pdf_is_read_without_tesseract(digital_pdf, monkeypatch):
    monkeypatch.setenv("PATH", "")

    result = OCRProcessor().process(digital_pdf)

    assert result.method == "pymupdf"
    assert result.page_count == 2
    for line in REPORT:
        assert line in result.text


@needs_tesseract
def test_a_scanned_pdf_goes_to_tesseract(scanned_pdf):
    result = OCRProcessor().process(scanned_pdf)

    assert result.method == "tesseract"
    assert result.page_count == 2
    assert "Laboratory" in result.text and "Troponin" in result.text
    assert result.confidence > 0.8


@needs_tesseract
def test_a_picture_goes_to_tesseract(picture):
    result = OCRProcessor().process(picture)

    assert result.method == "tesseract"
    assert "Troponin" in result.text


@needs_tesseract
def test_a_blank_page_has_no_text_and_no_confidence(tmp_path):
    path = tmp_path / "blank.pdf"
    with pymupdf.open() as document:
        document.new_page()
        document.save(path)

    result = OCRProcessor().process(path)

    assert result.confidence == 0.0
    assert result.text.replace("--- Page 1 ---", "").strip() == ""


async def test_reads_without_blocking_the_server(digital_pdf):
    result = await OCRProcessor().process_async(digital_pdf)

    assert result.page_count == 2


def test_a_missing_file_is_reported(tmp_path):
    with pytest.raises(OCRError, match="File not found"):
        OCRProcessor().process(tmp_path / "nothing.pdf")


def test_a_file_that_is_not_a_document_is_reported(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_text("this is not a PDF")

    with pytest.raises(OCRError, match="Failed to process document"):
        OCRProcessor().process(path)
