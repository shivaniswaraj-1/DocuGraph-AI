"""Exceptions raised by the PDF extraction layer."""


class PDFExtractionError(Exception):
    """Base class for all PDF extraction failures."""


class InvalidPDFError(PDFExtractionError):
    """The input is empty, corrupted or not a PDF document."""


class EncryptedPDFError(PDFExtractionError):
    """The PDF is password protected and cannot be opened without a password."""


class OCRNotAvailableError(PDFExtractionError):
    """OCR was requested but no OCR engine has been integrated/configured."""
