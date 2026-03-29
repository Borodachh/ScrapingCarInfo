"""Deduplication strategies for the dataset."""

from __future__ import annotations

import hashlib

import pandas as pd
import structlog

logger = structlog.get_logger()


def exact_dedup(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicates by hash(source + source_url).

    Args:
        df: DataFrame with 'source' and 'source_url' columns (or 'record_id').

    Returns:
        Deduplicated DataFrame.
    """
    before = len(df)

    if "source" in df.columns and "source_url" in df.columns:
        df = df.copy()
        df["_dedup_hash"] = df.apply(
            lambda r: hashlib.sha256(f"{r.get('source', '')}:{r.get('source_url', '')}".encode()).hexdigest(),
            axis=1,
        )
        df = df.drop_duplicates(subset=["_dedup_hash"], keep="first")
        df = df.drop(columns=["_dedup_hash"])
    else:
        df = df.drop_duplicates(keep="first")

    after = len(df)
    logger.info("exact_dedup", before=before, after=after, removed=before - after)
    return df


def fuzzy_dedup(
    df: pd.DataFrame,
    mileage_tolerance: int = 5000,
) -> pd.DataFrame:
    """Remove fuzzy duplicates — same car + same failure at similar mileage.

    Groups by (brand, model, year, engine, transmission, component, failure_type)
    and removes records where mileage differs by less than mileage_tolerance.

    Args:
        df: DataFrame with normalized columns.
        mileage_tolerance: Max mileage difference in km to consider a duplicate.

    Returns:
        Deduplicated DataFrame.
    """
    before = len(df)

    group_cols = ["brand", "model", "year", "component", "failure_type"]
    available_cols = [c for c in group_cols if c in df.columns]

    if not available_cols or "mileage_km" not in df.columns:
        logger.info("fuzzy_dedup_skipped", reason="missing columns")
        return df

    keep_mask = pd.Series(True, index=df.index)

    for _, group in df.groupby(available_cols, dropna=False):
        if len(group) <= 1:
            continue

        sorted_group = group.sort_values("mileage_km", na_position="last")
        indices = sorted_group.index.tolist()
        mileages = sorted_group["mileage_km"].tolist()

        for i in range(1, len(indices)):
            prev_m = mileages[i - 1]
            curr_m = mileages[i]
            if prev_m is not None and curr_m is not None:
                if abs(curr_m - prev_m) <= mileage_tolerance:
                    keep_mask[indices[i]] = False

    df = df[keep_mask]
    after = len(df)
    logger.info("fuzzy_dedup", before=before, after=after, removed=before - after)
    return df


def deduplicate(
    df: pd.DataFrame,
    mileage_tolerance: int = 5000,
) -> pd.DataFrame:
    """Run full deduplication pipeline: exact then fuzzy.

    Args:
        df: Input DataFrame.
        mileage_tolerance: Tolerance for fuzzy mileage matching.

    Returns:
        Deduplicated DataFrame.
    """
    df = exact_dedup(df)
    df = fuzzy_dedup(df, mileage_tolerance=mileage_tolerance)
    return df
