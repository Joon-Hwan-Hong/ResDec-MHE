"""Shared writer for the supplementary-table workbooks.

The six ``build_supp_table_s*.py`` scripts each assemble a dict of named
sheets and then write them to one openpyxl workbook with the header row
frozen. Two of them additionally autosize every column up to a per-script
maximum width. ``write_supp_workbook`` is the single place that owns the
ExcelWriter, the freeze-pane, and the optional column autosize so every
table script writes its workbook identically.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl.utils import get_column_letter


def write_supp_workbook(
    sheets: dict[str, pd.DataFrame],
    out_path: str | Path,
    *,
    autosize: bool = True,
    max_width: int = 80,
) -> None:
    """Write ``sheets`` to one xlsx workbook with frozen headers.

    Parameters
    ----------
    sheets
        Ordered mapping of sheet name to DataFrame. Each frame is written
        with ``index=False`` and the header row frozen (``freeze_panes="A2"``).
    out_path
        Destination workbook path. The parent directory is created.
    autosize
        When True, set each column's width to the longer of its header and
        its widest non-null body cell (string length) plus two, capped at
        ``max_width``. When False, leave column widths at the openpyxl
        default.
    max_width
        Upper bound on autosized column width. Ignored when ``autosize`` is
        False.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            ws.freeze_panes = "A2"
            if not autosize:
                continue
            for idx, col in enumerate(df.columns, start=1):
                header_len = len(str(col))
                body = df[col].dropna().astype(str)
                body_len = int(body.map(len).max()) if not body.empty else 0
                width = min(max(header_len, body_len) + 2, max_width)
                ws.column_dimensions[get_column_letter(idx)].width = width
