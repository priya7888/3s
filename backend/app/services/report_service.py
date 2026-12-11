import re
import threading
from typing import List, Optional
from datetime import datetime
from sqlalchemy.orm import Session
from sqlalchemy import desc
from ..models.safety_report import SafetyReport, AnalysisStatusEnum
from ..models.ai_analysis import AIAnalysis
from ..models.user import User
from ..schemas.safety_report import SafetyReportCreate, SafetyReportListItem
from ..dependencies import is_admin_user

_report_id_lock = threading.Lock()

def generate_report_reference(db: Session, org_id: str) -> str:
    """Generates a unified sequential report reference ID scoped to the organization: ID-01, ID-02, ..."""
    existing_refs = db.query(SafetyReport.report_reference).filter(
        SafetyReport.organization_id == org_id
    ).all()
    max_num = 0
    for (ref,) in existing_refs:
        if not ref:
            continue
        m = re.match(r"^ID-(\d+)$", str(ref).strip(), re.IGNORECASE)
        if m:
            num = int(m.group(1))
            if num > max_num:
                max_num = num

    next_num = max_num + 1
    candidate = f"ID-{next_num:02d}"
    while db.query(SafetyReport).filter(
        SafetyReport.organization_id == org_id,
        SafetyReport.report_reference == candidate
    ).first():
        next_num += 1
        candidate = f"ID-{next_num:02d}"
    return candidate

def create_report(db: Session, report_data: SafetyReportCreate, user: User) -> SafetyReport:
    """Creates a new safety report under the authenticated user's organization."""
    # Normalize report type string
    norm_type = report_data.report_type.upper().replace("-", "_").replace(" ", "_")
    if norm_type not in ["UNSAFE_ACT", "UNSAFE_CONDITION", "NEAR_MISS", "INCIDENT"]:
        norm_type = "UNSAFE_CONDITION"

    raw_desc = report_data.description.strip()
    try:
        from ..ai_services.preprocessing import normalize_safety_spelling
        norm_desc = normalize_safety_spelling(raw_desc)
    except Exception:
        norm_desc = raw_desc

    with _report_id_lock:
        ref_id = generate_report_reference(db, user.organization_id)
        db_report = SafetyReport(
            report_reference=ref_id,
            organization_id=user.organization_id,
            user_id=user.id,
            report_type=norm_type,
            original_description=raw_desc,
            normalized_description=norm_desc,
            description=raw_desc,
            location=report_data.location.strip(),
            report_date=report_data.report_date.strip() if report_data.report_date and report_data.report_date.strip() else datetime.utcnow().strftime("%Y-%m-%d"),
            additional_context=report_data.additional_context.strip() if report_data.additional_context else None,
            incident_latitude=report_data.incident_latitude,
            incident_longitude=report_data.incident_longitude,
            incident_address=report_data.incident_address.strip() if report_data.incident_address else None,
            incident_location_name=report_data.incident_location_name.strip() if report_data.incident_location_name else None,
            assigned_admin_id=getattr(user, "assigned_admin_id", None),
            analysis_status=AnalysisStatusEnum.PENDING.value
        )
        db.add(db_report)
        db.commit()
        db.refresh(db_report)
    return db_report

def get_organization_reports(
    db: Session,
    org_id: str,
    search: Optional[str] = None,
    report_type: Optional[str] = None,
    analysis_status: Optional[str] = None,
    user: Optional[User] = None
) -> List[SafetyReportListItem]:
    """Retrieves reports scoped by role: Workers see only their own; every Admin sees all worker and admin reports."""
    if user and is_admin_user(user):
        query = db.query(SafetyReport)
    elif user:
        # Field Worker: strictly sees only their own reports
        query = db.query(SafetyReport).filter(
            SafetyReport.organization_id == org_id,
            SafetyReport.user_id == user.id
        )
    else:
        query = db.query(SafetyReport).filter(SafetyReport.organization_id == org_id)

    if report_type and report_type.upper() != "ALL":
        query = query.filter(SafetyReport.report_type == report_type.upper())
    
    if analysis_status and analysis_status.upper() != "ALL":
        query = query.filter(SafetyReport.analysis_status == analysis_status.upper())

    if search and search.strip():
        term = f"%{search.strip()}%"
        query = query.filter(
            (SafetyReport.report_reference.ilike(term)) |
            (SafetyReport.description.ilike(term)) |
            (SafetyReport.location.ilike(term))
        )

    reports = query.order_by(desc(SafetyReport.created_at)).all()
    
    from ..ai_services.sif_assessment import compute_maut_risk_score
    from ..ai_services.risk_scoring import get_risk_priority

    result = []
    for r in reports:
        sif_assessment = None
        identified_hazard = None
        ai_score = None
        risk_priority = None
        sif_confidence = None
        if r.ai_analysis:
            sif_assessment = r.ai_analysis.sif_precursor_assessment
            identified_hazard = r.ai_analysis.identified_hazard
            ai_score = compute_maut_risk_score(
                hazard=r.ai_analysis.identified_hazard,
                energy_source=r.ai_analysis.energy_source,
                exposure=r.ai_analysis.exposure,
                barrier_status=r.ai_analysis.barrier_information or "BARRIER_INSUFFICIENT_INFO",
                text=r.description or ""
            )
            risk_priority = get_risk_priority(ai_score)
            sif_confidence = 90.0 if sif_assessment == "YES" else 85.0
            
        raw_status = (r.status or "Open").strip()
        has_completed_feedback = any(
            (fb.review_status or "").upper() == "COMPLETED" for fb in (r.feedbacks or [])
        )
        if raw_status.lower() in ["completed", "complete", "closed"] or has_completed_feedback:
            effective_status = "Completed"
        elif raw_status.lower() in ["open", ""]:
            effective_status = "Under Review"
        else:
            effective_status = raw_status

        result.append(SafetyReportListItem(
            id=r.id,
            report_reference=r.report_reference,
            organization_id=r.organization_id,
            user_id=r.user_id,
            reporter_name=r.user.full_name if r.user else None,
            reporter_email=r.user.email if r.user else None,
            assigned_admin_id=r.assigned_admin_id,
            assigned_admin_name=r.assigned_admin.full_name if r.assigned_admin else None,
            report_type=r.report_type,
            description=r.description,
            original_description=r.original_description or r.description,
            normalized_description=r.normalized_description or r.description,
            location=r.location,
            report_date=r.report_date,
            additional_context=r.additional_context,
            incident_latitude=r.incident_latitude,
            incident_longitude=r.incident_longitude,
            incident_address=r.incident_address,
            incident_location_name=r.incident_location_name,
            analysis_status=r.analysis_status,
            status=effective_status,
            sif_precursor_assessment=sif_assessment,
            identified_hazard=identified_hazard,
            ai_score=ai_score,
            risk_priority=risk_priority,
            sif_confidence=sif_confidence,
            created_at=r.created_at
        ))
    result.sort(key=lambda item: (item.ai_score if item.ai_score is not None else -1, item.id), reverse=True)
    return result


def get_report_by_id(db: Session, report_id: int, org_id: str, user: Optional[User] = None) -> Optional[SafetyReport]:
    """Gets safety report, allowing any Admin to access any report and scoping non-admins to their organization."""
    if user and is_admin_user(user):
        return db.query(SafetyReport).filter(SafetyReport.id == report_id).first()
    return db.query(SafetyReport).filter(
        SafetyReport.id == report_id,
        SafetyReport.organization_id == org_id
    ).first()

def find_duplicate_report(
    db: Session,
    org_id: Optional[str],
    report_data: SafetyReportCreate
) -> Optional[SafetyReport]:
    """
    Finds an existing report in the database matching the composite duplicate key:
    (optional organization_id) + report_date + normalized location + normalized report_type + normalized description.
    """
    clean_date = report_data.report_date.strip()
    norm_type = report_data.report_type.upper().replace("-", "_").replace(" ", "_")
    if norm_type not in ["UNSAFE_ACT", "UNSAFE_CONDITION", "NEAR_MISS"]:
        norm_type = "UNSAFE_CONDITION"

    norm_target_loc = " ".join(report_data.location.strip().lower().split())
    norm_target_desc = " ".join(report_data.description.strip().lower().split())
    norm_target_ctx = " ".join((report_data.additional_context or "").strip().lower().split())

    # Filter by indexed fields first: (optional organization_id), report_date, report_type
    query = db.query(SafetyReport).filter(
        SafetyReport.report_date == clean_date,
        SafetyReport.report_type == norm_type
    )
    if org_id is not None:
        query = query.filter(SafetyReport.organization_id == org_id)
    candidates = query.all()

    for candidate in candidates:
        candidate_loc = " ".join((candidate.location or "").strip().lower().split())
        candidate_desc = " ".join((candidate.description or "").strip().lower().split())
        candidate_ctx = " ".join((candidate.additional_context or "").strip().lower().split())
        if candidate_loc == norm_target_loc and candidate_desc == norm_target_desc and candidate_ctx == norm_target_ctx:
            return candidate

    return None

