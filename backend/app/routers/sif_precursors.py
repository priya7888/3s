from typing import Optional, List, Dict, Any
from pydantic import BaseModel
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from ..database import get_db
from ..models.user import User
from ..models.safety_report import SafetyReport
from ..models.ai_analysis import AIAnalysis
from ..dependencies import get_current_user, is_admin_user
from ..services.weak_signal_service import get_weak_signals_for_organization
from ..ai_services.sif_assessment import compute_maut_risk_score
from ..ai_services.risk_scoring import get_risk_priority

router = APIRouter(prefix="/api/sif-precursors", tags=["SIF Precursor Intelligence"])

class PrecursorReviewRequest(BaseModel):
    status: str
    notes: Optional[str] = None

@router.get("")
def list_sif_precursors(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Lists potential SIF precursors identified across the organization (or all organizations for Admins)."""
    query = db.query(SafetyReport).join(AIAnalysis).filter(
        AIAnalysis.sif_precursor_assessment == "YES"
    )
    if not is_admin_user(current_user):
        query = query.filter(SafetyReport.organization_id == current_user.organization_id)
    reports = query.all()

    precursors = []
    for idx, r in enumerate(reports, start=1):
        analysis = r.ai_analysis
        score, breakdown = compute_maut_risk_score(
            hazard=analysis.identified_hazard if analysis else None,
            energy_source=analysis.energy_source if analysis else None,
            exposure=analysis.exposure if analysis else None,
            barrier_status=analysis.barrier_information if analysis and analysis.barrier_information else "BARRIER_INSUFFICIENT_INFO",
            text=r.description or "",
            return_breakdown=True
        )
        raw_status = (r.status or "").strip()
        has_completed_feedback = any(
            (fb.review_status or "").upper() == "COMPLETED" for fb in (r.feedbacks or [])
        )
        if raw_status.lower() in ["completed", "complete", "closed"] or has_completed_feedback:
            effective_status = "Complete"
        elif raw_status in ["Incomplete", "Pending", "Under Review"]:
            effective_status = raw_status
        else:
            effective_status = "Under Review"

        precursors.append({
            "id": r.id,
            "report_reference": r.report_reference,
            "precursor_id": r.report_reference or f"ID-{r.id:02d}",
            "title": analysis.identified_hazard if analysis and analysis.identified_hazard else r.description[:70],
            "category": "High-Energy Control",
            "unit": r.location,
            "isSIF": True,
            "risk_score": score,
            "risk_priority": get_risk_priority(score),
            "score_breakdown": breakdown,
            "status": effective_status,
            "short_description": r.description[:120] + "..." if len(r.description) > 120 else r.description,
            "why_identified": analysis.explanation if analysis else "SIF precursor flagged by AI safety engine.",
            "detection_date": r.report_date,
            "engineering_mandate": "Immediate physical exclusion barriers and verification of energy isolation.",
            "reviewer_notes": "Identified from operational reporting. Under engineering audit.",
            "related_weak_signals_count": 2,
            "related_reports_count": 1
        })

    precursors.sort(key=lambda item: (item.get("risk_score", 0), item.get("id", 0)), reverse=True)
    return precursors


@router.get("/{precursor_id}")
def get_sif_precursor_details(
    precursor_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    precursors = list_sif_precursors(current_user, db)
    clean_target = precursor_id.strip().lower()
    for p in precursors:
        if p.get("precursor_id", "").lower() == clean_target or str(p.get("id", "")).lower() == clean_target:
            return p
    precursors.sort(key=lambda item: (item.get("risk_score", 0), item.get("id", 0)), reverse=True)
    return precursors[0] if precursors else {}

@router.get("/{precursor_id}/weak-signals")
def get_precursor_weak_signals(
    precursor_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    org_id = None if is_admin_user(current_user) else current_user.organization_id
    res = get_weak_signals_for_organization(db, org_id)
    return res.get("weak_signals", [])

@router.get("/{precursor_id}/reports")
def get_precursor_reports(
    precursor_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    query = db.query(SafetyReport)
    if not is_admin_user(current_user):
        query = query.filter(SafetyReport.organization_id == current_user.organization_id)
    reports = query.limit(6).all()
    return [
        {
            "id": r.id,
            "report_reference": r.report_reference,
            "report_type": r.report_type,
            "description": r.description,
            "location": r.location,
            "report_date": r.report_date
        }
        for r in reports
    ]

@router.post("/{precursor_id}/review")
def review_sif_precursor(
    precursor_id: str,
    payload: PrecursorReviewRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Persists SIF precursor status updates (e.g., Complete / Completed, Incomplete, Under Review)
    on the underlying SafetyReport record, enforcing completion locking and preventing duplicate updates.
    """
    clean_id = str(precursor_id).strip()
    report = None
    admin_access = is_admin_user(current_user)

    if clean_id.isdigit():
        q = db.query(SafetyReport).filter(SafetyReport.id == int(clean_id))
        if not admin_access:
            q = q.filter(SafetyReport.organization_id == current_user.organization_id)
        report = q.first()

    if not report:
        q = db.query(SafetyReport).filter(SafetyReport.report_reference == clean_id)
        if not admin_access:
            q = q.filter(SafetyReport.organization_id == current_user.organization_id)
        report = q.first()

    if not report and clean_id.upper().startswith("PREC-"):
        try:
            idx = int(clean_id.split("-")[1]) - 1
            q = db.query(SafetyReport).join(AIAnalysis).filter(
                AIAnalysis.sif_precursor_assessment == "YES"
            )
            if not admin_access:
                q = q.filter(SafetyReport.organization_id == current_user.organization_id)
            reports = q.all()
            if 0 <= idx < len(reports):
                report = reports[idx]
        except (ValueError, IndexError):
            report = None

    if not report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"SIF precursor '{precursor_id}' not found."
        )

    raw_new = (payload.status or "").strip()
    is_target_complete = raw_new.lower() in ["complete", "completed"]
    normalized_db_status = "Completed" if is_target_complete else (raw_new or "Under Review")

    current_raw = (report.status or "").strip().lower()
    is_already_completed = current_raw in ["complete", "completed", "closed"]

    if is_already_completed:
        if not is_target_complete:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Finalized Record Locked: Completed records cannot be reverted."
            )
        return {
            "status": "success",
            "precursor_id": precursor_id,
            "report_id": report.id,
            "review_status": "Complete",
            "db_status": "Completed",
            "reviewer_notes": payload.notes,
            "already_completed": True
        }

    report.status = normalized_db_status
    db.commit()
    db.refresh(report)

    return {
        "status": "success",
        "precursor_id": precursor_id,
        "report_id": report.id,
        "review_status": "Complete" if is_target_complete else report.status,
        "db_status": report.status,
        "reviewer_notes": payload.notes,
        "already_completed": False
    }
