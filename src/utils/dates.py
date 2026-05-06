from datetime import datetime, timezone
from zoneinfo import ZoneInfo


def utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


def to_utc(dt: datetime, source_tz: str = "UTC") -> datetime:
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc)
    return dt.replace(tzinfo=ZoneInfo(source_tz)).astimezone(timezone.utc)


def season_from_date(dt: datetime) -> str:
    """Return 'YYYY-YY' season string. Season boundary is 1 July."""
    year = dt.year
    if dt.month >= 7:
        return f"{year}-{str(year + 1)[-2:]}"
    return f"{year - 1}-{str(year)[-2:]}"
