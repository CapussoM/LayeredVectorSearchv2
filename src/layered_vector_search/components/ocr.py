"""Local PDF text extraction with OCR fallback."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader


class PypdfTesseractOCR:
    """Extracts PDF text via pypdf, then OCRs rendered pages when text is sparse."""

    def __init__(self, min_text_chars: int = 80, ocr_lang: str = "eng") -> None:
        self.min_text_chars = min_text_chars
        self.ocr_lang = ocr_lang

    def extract_text(self, pdf_path: Path) -> str:
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        reader = PdfReader(str(pdf_path))
        text_parts: list[str] = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                text_parts.append(page_text)

        extracted_text = "\n".join(text_parts).strip()
        if len(extracted_text) >= self.min_text_chars:
            return extracted_text

        ocr_text = self._run_ocr(pdf_path)
        merged = "\n".join(part for part in [extracted_text, ocr_text] if part).strip()
        if not merged:
            raise ValueError("No text extracted from PDF")
        return merged

    def _run_ocr(self, pdf_path: Path) -> str:
        try:
            from pdf2image import convert_from_path
            import pytesseract
        except ImportError as exc:
            raise RuntimeError(
                "OCR fallback requires pytesseract and pdf2image. "
                "Install extras with: pip install '.[ocr]'"
            ) from exc

        images = convert_from_path(str(pdf_path))
        text_parts = [pytesseract.image_to_string(image, lang=self.ocr_lang) for image in images]
        return "\n".join(part for part in text_parts if part.strip()).strip()
