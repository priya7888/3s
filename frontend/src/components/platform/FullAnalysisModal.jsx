import React, { useState, useMemo } from 'react';
import { X } from 'lucide-react';
import { useAuth } from '../../context/AuthContext';
import AdminNavigationModal from './maps/AdminNavigationModal';
import ReportAnalysisCard, { extractConciseRootCause } from './ReportAnalysisCard';

export default function FullAnalysisModal({ report, onClose }) {
  if (!report) return null;

  const { user } = useAuth() || {};
  const [showAdminNavModal, setShowAdminNavModal] = useState(false);

  const isAdmin = useMemo(() => {
    try {
      const raw = localStorage.getItem('safetyai_user');
      const u = raw ? JSON.parse(raw) : user;
      if (!u) return false;
      const isNormal =
        u?.role === 'NORMAL_USER' ||
        u?.role_name === 'Normal User' ||
        u?.is_admin === false ||
        (u?.email && u.email.toLowerCase().includes('user'));
      if (isNormal) return false;
      return Boolean(
        u?.is_admin === true ||
        u?.role === 'ADMINISTRATOR' ||
        u?.role === 'CHIEF_HSE_AUDITOR' ||
        u?.role_name === 'Administrator' ||
        (u?.email && u.email.toLowerCase().includes('admin'))
      );
    } catch {
      return false;
    }
  }, [user]);

  const analysis = report.analysis || report.ai_analysis || {};
  const isSIF =
    report.sif_precursor_assessment === 'YES' ||
    report.sif_precursor === 'YES' ||
    report.is_sif === true ||
    analysis.sif_precursor === 'YES';

  const riskScore =
    report.ai_score ??
    report.ai_sif_score ??
    report.sif_score ??
    report.risk_score ??
    analysis.risk_score ??
    (isSIF ? 88 : 28);

  const primaryHazard =
    report.identified_hazard ||
    report.hazard ||
    analysis.identified_hazard ||
    analysis.hazard ||
    'Hazard Assessment Completed';

  const detectedHazards = Array.isArray(analysis.detected_hazards) && analysis.detected_hazards.length > 0
    ? analysis.detected_hazards
    : Array.isArray(report.detected_hazards)
    ? report.detected_hazards
    : [];

  const statement = report.statement || report.description || report.desc || '';
  const reasoning =
    analysis.explanation ||
    analysis.explainable_reasoning ||
    report.explainable_reasoning ||
    '';
  const barrierStatus =
    report.barrier_status ||
    analysis.barrier_status ||
    '';

  const rootCause = extractConciseRootCause({
    statement,
    reasoning,
    barrierStatus,
    primaryHazard
  });

  const correctiveActions = useMemo(() => {
    if (Array.isArray(analysis.recommended_controls) && analysis.recommended_controls.length > 0) {
      return analysis.recommended_controls;
    }
    if (Array.isArray(report.recommended_controls) && report.recommended_controls.length > 0) {
      return report.recommended_controls;
    }
    if (Array.isArray(analysis.corrective_actions) && analysis.corrective_actions.length > 0) {
      return analysis.corrective_actions;
    }
    if (Array.isArray(report.corrective_actions) && report.corrective_actions.length > 0) {
      return report.corrective_actions;
    }
    const rawAction = report.recommended_action || report.immediateAction || '';
    if (typeof rawAction === 'string' && rawAction.trim()) {
      const splitItems = rawAction
        .split(/[;\n]+/)
        .map((s) => s.trim())
        .filter(Boolean);
      if (splitItems.length > 0) return splitItems;
    }
    return ['Immediate physical barrier enforcement and safety inspection.'];
  }, [analysis, report]);

  const unitName =
    report.facility_unit ||
    report.exactLocation ||
    report.site ||
    report.unit ||
    report.location ||
    'Unit 1';

  const displayLocation =
    report.incident_address ||
    report.incident_location_name ||
    report.location ||
    report.site ||
    unitName ||
    'Unit 1';

  const incidentLocation = useMemo(() => {
    let lat = report.incident_latitude ?? report.latitude ?? report.lat;
    let lng = report.incident_longitude ?? report.longitude ?? report.lng;
    const name = report.incident_location_name || report.location || report.exactLocation || unitName;
    const address = report.incident_address || name;

    if (typeof lat !== 'number' || typeof lng !== 'number' || Number.isNaN(lat) || Number.isNaN(lng)) {
      if (String(displayLocation).toLowerCase().includes('sivaraopeta')) {
        lat = 17.0005;
        lng = 81.8040;
      } else {
        lat = 12.9716;
        lng = 77.5946;
      }
    }

    return {
      latitude: Number(lat),
      longitude: Number(lng),
      name,
      address
    };
  }, [report, unitName, displayLocation]);

  const riskLevel =
    riskScore > 66 ? 'High Risk' :
    riskScore >= 33 ? 'Medium Risk' : 'Low Risk';

  return (
    <>
      <div
        className="fixed inset-0 z-50 bg-slate-950/65 backdrop-blur-sm flex items-center justify-center p-4 sm:p-6 overflow-y-auto animate-in fade-in duration-200"
        onClick={onClose}
      >
        <div
          className="w-full max-w-2xl max-h-[90vh] overflow-y-auto rounded-2xl shadow-2xl"
          onClick={(e) => e.stopPropagation()}
        >
          <ReportAnalysisCard
            riskScore={riskScore}
            primaryHazard={primaryHazard}
            detectedHazards={detectedHazards}
            rootCause={rootCause}
            correctiveActions={correctiveActions}
            location={displayLocation}
            isAdmin={isAdmin}
            onOpenMap={() => setShowAdminNavModal(true)}
            headerRight={
              <button
                type="button"
                onClick={onClose}
                className="w-8 h-8 rounded-xl bg-stone-100 hover:bg-stone-200 text-slate-500 hover:text-slate-900 border border-stone-200 flex items-center justify-center transition-colors cursor-pointer"
                title="Close"
                aria-label="Close report analysis"
              >
                <X className="w-4 h-4" />
              </button>
            }
          />
        </div>
      </div>

      {isAdmin && showAdminNavModal && (
        <AdminNavigationModal
          isOpen={showAdminNavModal}
          onClose={() => setShowAdminNavModal(false)}
          incidentLocation={incidentLocation}
          riskScore={riskScore}
          riskLevel={riskLevel}
          incidentType={report.report_type || 'Safety Observation'}
        />
      )}
    </>
  );
}
