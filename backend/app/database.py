from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import declarative_base, sessionmaker
from .config import settings

DATABASE_URL = settings.DATABASE_URL

if DATABASE_URL.startswith("sqlite"):
    engine = create_engine(
        DATABASE_URL, 
        connect_args={"check_same_thread": False}
    )
    # Enable SQLite foreign key constraints
    @event.listens_for(engine, "connect")
    def set_sqlite_pragma(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()
else:
    engine = create_engine(DATABASE_URL)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def ensure_database_schema():
    """Ensures incident location and supervisor columns exist in SQLite database."""
    with engine.connect() as conn:
        try:
            # Check safety_reports table
            result = conn.execute(text("PRAGMA table_info(safety_reports)"))
            existing_cols = {row[1] for row in result.fetchall()}
            if existing_cols:
                new_cols = [
                    ("incident_latitude", "FLOAT"),
                    ("incident_longitude", "FLOAT"),
                    ("incident_address", "VARCHAR(500)"),
                    ("incident_location_name", "VARCHAR(200)"),
                    ("assigned_admin_id", "INTEGER"),
                    ("status", "VARCHAR(50) DEFAULT 'Open'")
                ]
                for col_name, col_type in new_cols:
                    if col_name not in existing_cols:
                        conn.execute(text(f"ALTER TABLE safety_reports ADD COLUMN {col_name} {col_type}"))
                conn.commit()

            # Check users table
            user_result = conn.execute(text("PRAGMA table_info(users)"))
            existing_user_cols = {row[1] for row in user_result.fetchall()}
            if existing_user_cols:
                new_user_cols = [
                    ("assigned_admin_id", "INTEGER"),
                    ("zone", "VARCHAR(100)")
                ]
                for col_name, col_type in new_user_cols:
                    if col_name not in existing_user_cols:
                        conn.execute(text(f"ALTER TABLE users ADD COLUMN {col_name} {col_type}"))
                conn.commit()
            # Ensure report_reference uniqueness is scoped per organization_id (not global)
            idx_row = conn.execute(text(
                "SELECT sql FROM sqlite_master WHERE type='index' AND name='ix_safety_reports_report_reference'"
            )).fetchone()
            if idx_row and idx_row[0] and "UNIQUE" in idx_row[0].upper():
                conn.execute(text("DROP INDEX ix_safety_reports_report_reference"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_safety_reports_report_reference ON safety_reports (report_reference)"))
                conn.commit()
            conn.execute(text(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_org_report_reference ON safety_reports (organization_id, report_reference)"
            ))
            conn.commit()
        except Exception as e:
            print("Database schema update notice:", e)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
