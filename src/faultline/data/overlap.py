"""Rows that appear in both training and test data (data.leakage.duplicate_across_split).

Static rules can't see this: the code splits correctly, but the raw data already holds copies
(re-scraped pages, resubmitted records, augmented images saved as new rows), so the split puts
copies on both sides and the test score rewards memorization. Rows are compared by content
hashes of the shared columns, leaving out the target and id-like columns (an id would make every
row look unique). Near-duplicates are not covered yet.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from faultline.data.frame import (
    as_str_columns,
    column_kind,
    data_finding,
    is_identifier,
    row_hashes,
    rows_preview,
)
from faultline.schema import Finding, Severity, Tier

MIN_IDENTIFYING = 0.5  # distinct rows / rows in train, on the compared columns


def identifying_share(df: pd.DataFrame, columns: list[str]) -> float:
    """How well the compared columns tell rows apart: 1.0 when every row is distinct. Low means
    the columns are a few flags or codes (jigsaw once its text is left out: five 0/1 labels), so
    rows match by coincidence and a match says nothing about copies."""
    if len(df) == 0 or not columns:
        return 0.0
    return len(np.unique(row_hashes(df, columns))) / len(df)


def is_free_text(s: pd.Series) -> bool:
    """Sentences, not keys: most values contain a space and are long. High-cardinality like an id,
    but it is the content itself, and a copied comment or review is the classic text leak."""
    if column_kind(s) != "categorical":
        return False
    v = s.dropna().astype(str).head(2000)
    if len(v) < 20:
        return False
    return bool(v.str.contains(" ").mean() >= 0.8 and v.str.len().median() >= 20)


def compared_columns(train: pd.DataFrame, test: pd.DataFrame, target: str | None) -> list[str]:
    """Shared columns minus the target and ids (an id makes every row unique), keeping free text."""
    return [
        c
        for c in test.columns
        if c in train.columns
        and c != target
        and (is_free_text(train[c]) or (not is_identifier(test[c]) and not is_identifier(train[c])))
    ]


def shared_rows(train: pd.DataFrame, test: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Positions of test rows whose content also appears in train."""
    return np.flatnonzero(np.isin(row_hashes(test, columns), row_hashes(train, columns)))


class SplitOverlapDetector:
    name = "split_overlap"
    version = "0.1"

    def __init__(self, min_rate: float = 0.01) -> None:
        self.min_rate = min_rate

    @property
    def id(self) -> str:
        return f"{self.name}@{self.version}"

    def check(
        self, train: pd.DataFrame, test: pd.DataFrame, *, dataset: str, target: str | None = None
    ) -> list[Finding]:
        """Row numbers in findings are 0-based positions in `test`."""
        tr, te = as_str_columns(train), as_str_columns(test)
        columns = compared_columns(tr, te, target)
        if not columns or len(te) == 0 or identifying_share(tr, columns) < MIN_IDENTIFYING:
            return []
        rows = shared_rows(tr, te, columns)
        rate = len(rows) / len(te)
        if rate < self.min_rate:
            return []
        return [
            data_finding(
                detector=self.id,
                type="data.leakage.duplicate_across_split",
                title=f"{rate:.1%} of test rows also appear in the training data",
                severity=Severity.high if rate >= 0.05 else Severity.medium,
                confidence=0.95,
                dataset=dataset,
                columns=columns if len(columns) <= 10 else [],
                rule_id="overlap.exact",
                explanation=f"{len(rows)} of {len(te)} test rows are exact copies of training rows "
                f"(compared on {len(columns)} columns, ignoring ids and the target). The model is scored "
                "partly on rows it memorized, so the test score overstates performance on new data.",
                fix="Drop duplicates before splitting (drop_duplicates on the feature columns), or split by "
                "a group key (GroupShuffleSplit) so copies of one record stay on one side.",
                metrics={
                    "shared_rows": len(rows),
                    "test_rows": len(te),
                    "rate": round(rate, 4),
                    "rows": rows_preview(rows),
                },
                tier=Tier.tier1,
            )
        ]
