"""
Purpose:        Render document records to artifacts: ground-truth JSON, PDF, PNG.
Responsibilities:
    - Serialize a record to canonical ground-truth JSON.
    - Lay out statements / invoices / receipts as PDFs (ReportLab).
    - Rasterize the PDF's first page to a vision-ready PNG (PyMuPDF, no system binaries).
Dependencies:   reportlab, pymupdf; models (stdlib json, decimal).
Future extensions: multi-page PNG for long statements; logo/watermark variety to
    stress the vision extractor; HTML render alternative.
"""
from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import fitz  # PyMuPDF
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from rag_multi.generation.models import (
    CreditCardStatement,
    Document,
    Invoice,
    Receipt,
)

_STYLES = getSampleStyleSheet()
_H1 = ParagraphStyle("h1", parent=_STYLES["Title"], fontSize=18, spaceAfter=2)
_H2 = ParagraphStyle("h2", parent=_STYLES["Normal"], fontSize=11, textColor=colors.grey)
_LABEL = ParagraphStyle("lbl", parent=_STYLES["Normal"], fontSize=9)

_ACCENT = colors.HexColor("#1f3a5f")
_LIGHT = colors.HexColor("#eef2f7")


def fmt_money(value: Decimal, currency: str = "USD") -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.2f}"


def write_ground_truth(doc: Document, path: Path) -> Path:
    """Write the canonical ground-truth JSON (the extraction oracle)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = doc.model_dump(mode="json")
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# PDF layout
# --------------------------------------------------------------------------- #
def _table(data: list[list], col_widths: list[float], *, header: bool = True,
           right_cols: tuple[int, ...] = ()) -> Table:
    tbl = Table(data, colWidths=col_widths, hAlign="LEFT")
    style = [
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, -2), 0.4, colors.HexColor("#d4dae3")),
    ]
    if header:
        style += [
            ("BACKGROUND", (0, 0), (-1, 0), _ACCENT),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ]
    for c in right_cols:
        style.append(("ALIGN", (c, 0), (c, -1), "RIGHT"))
    tbl.setStyle(TableStyle(style))
    return tbl


def _summary(rows: list[tuple[str, str]], emphasize_last: bool = True) -> Table:
    data = [[k, v] for k, v in rows]
    tbl = Table(data, colWidths=[3.2 * inch, 2.0 * inch], hAlign="LEFT")
    style = [
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (1, 0), (1, -1), "RIGHT"),
        ("BACKGROUND", (0, 0), (-1, -1), _LIGHT),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if emphasize_last:
        style += [
            ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
            ("LINEABOVE", (0, -1), (-1, -1), 0.6, _ACCENT),
        ]
    tbl.setStyle(TableStyle(style))
    return tbl


def _statement_flowables(doc: CreditCardStatement) -> list:
    flow = [
        Paragraph(f"{doc.issuer}", _H1),
        Paragraph(f"{doc.product} &nbsp;·&nbsp; Statement", _H2),
        Spacer(1, 10),
        _summary([
            ("Cardholder", doc.cardholder),
            ("Card ending", f"****{doc.card_last4}"),
            ("Statement date", doc.statement_date.isoformat()),
            ("Billing period", f"{doc.period_start.isoformat()} – {doc.period_end.isoformat()}"),
            ("Payment due date", doc.payment_due_date.isoformat()),
        ], emphasize_last=False),
        Spacer(1, 12),
        _summary([
            ("Previous balance", fmt_money(doc.previous_balance)),
            ("Payments & credits", fmt_money(-doc.payments_credits)),
            ("Purchases", fmt_money(doc.purchases)),
            ("Fees charged", fmt_money(doc.fees)),
            ("Minimum payment due", fmt_money(doc.minimum_payment)),
            ("New balance", fmt_money(doc.new_balance)),
        ]),
        Spacer(1, 14),
        Paragraph("<b>Transactions</b>", _STYLES["Normal"]),
        Spacer(1, 4),
    ]
    rows = [["Date", "Description", "Vendor", "Amount"]]
    for t in doc.transactions:
        rows.append([t.posted_date.isoformat(), t.description, t.vendor, fmt_money(t.amount)])
    flow.append(_table(rows, [0.9 * inch, 2.8 * inch, 1.6 * inch, 1.0 * inch], right_cols=(3,)))
    return flow


def _billed_flowables(doc: Invoice | Receipt, *, title: str, meta: list[tuple[str, str]]) -> list:
    flow = [
        Paragraph(doc.vendor, _H1),
        Paragraph(f"{doc.vendor_category} &nbsp;·&nbsp; {title}", _H2),
        Spacer(1, 10),
        _summary(meta, emphasize_last=False),
        Spacer(1, 12),
    ]
    rows = [["Description", "Qty", "Unit price", "Amount"]]
    for li in doc.line_items:
        rows.append([li.description, str(li.quantity), fmt_money(li.unit_price), fmt_money(li.amount)])
    flow.append(_table(rows, [3.3 * inch, 0.7 * inch, 1.2 * inch, 1.1 * inch], right_cols=(1, 2, 3)))
    flow += [
        Spacer(1, 12),
        _summary([
            ("Subtotal", fmt_money(doc.subtotal)),
            ("Tax", fmt_money(doc.tax)),
            ("Total", fmt_money(doc.total)),
        ]),
    ]
    return flow


def _flowables_for(doc: Document) -> list:
    if isinstance(doc, CreditCardStatement):
        return _statement_flowables(doc)
    if isinstance(doc, Invoice):
        return _billed_flowables(doc, title="Invoice", meta=[
            ("Invoice number", doc.invoice_number),
            ("Issue date", doc.issue_date.isoformat()),
            ("Due date", doc.due_date.isoformat()),
            ("Bill to", doc.bill_to),
        ])
    if isinstance(doc, Receipt):
        return _billed_flowables(doc, title="Receipt", meta=[
            ("Receipt number", doc.receipt_number),
            ("Date", doc.purchased_at.isoformat()),
            ("Payment method", doc.payment_method),
        ])
    raise TypeError(f"unrenderable document: {type(doc)!r}")


def render_pdf(doc: Document, path: Path) -> Path:
    """Render a document record to a PDF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    template = SimpleDocTemplate(
        str(path), pagesize=LETTER,
        topMargin=0.7 * inch, bottomMargin=0.7 * inch,
        leftMargin=0.8 * inch, rightMargin=0.8 * inch,
        title=doc.doc_id,
    )
    template.build(_flowables_for(doc))
    return path


def rasterize(pdf_path: Path, png_path: Path, dpi: int = 150) -> Path:
    """Rasterize the PDF's first page to a PNG (vision-ready)."""
    png_path.parent.mkdir(parents=True, exist_ok=True)
    with fitz.open(pdf_path) as pdf:
        page = pdf.load_page(0)
        pix = page.get_pixmap(dpi=dpi)
        pix.save(str(png_path))
    return png_path
