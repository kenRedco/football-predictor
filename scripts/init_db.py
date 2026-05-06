"""One-shot DB initialisation. Idempotent — safe to re-run."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import create_engine, text

from config.settings import settings
from src.data.storage.models import Base


def init_db() -> None:
    settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
    settings.RAW_DIR.mkdir(parents=True, exist_ok=True)
    settings.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    engine = create_engine(settings.DATABASE_URL, echo=False)

    if "sqlite" in settings.DATABASE_URL:
        with engine.begin() as conn:
            conn.execute(text("PRAGMA journal_mode=WAL"))

    Base.metadata.create_all(bind=engine)
    engine.dispose()
    print(f"Database initialised at: {settings.DATABASE_URL}")


if __name__ == "__main__":
    init_db()
