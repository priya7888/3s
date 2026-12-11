import React from 'react';
import { MapPin } from 'lucide-react';

/**
 * Extracts a concise 1-2 line root cause directly from the observation statement
 * or AI reasoning, falling back to barrier status / hazard summary.
 */
export function extractConciseRootCause({
  statement = '',
  reasoning = '',
  barrierStatus = '',
  primaryHazard = ''
}) {
  const rawStatement = String(statement || '').replace(/\s+/g, ' ').trim();
  const fullReasoning = String(reasoning || '').replace(/\s+/g, ' ').trim();

  if (rawStatement) {
    const causeMatch = rawStatement.match(
      /(?:due to|because of|because|caused by|resulting from|from)\s+([^.;!\n]+)/i
    );
    const missingMatch = rawStatement.match(
      /(?:without|missing|unhooked|bypassed|damaged|broken|leaking|overloaded|failed(?:\s+to)?|no\s+(?:continuous|proper|safety)?)\s+([^.;!\n]+)/i
    );
    if (causeMatch && causeMatch[1]) {
      const phrase = causeMatch[1].trim();
      return `Caused by ${phrase.charAt(0).toLowerCase() + phrase.slice(1)}.`;
    }
    if (missingMatch && missingMatch[0]) {
      const phrase = missingMatch[0].trim();
      return `${phrase.charAt(0).toUpperCase() + phrase.slice(1)}.`;
    }
  }

  if (fullReasoning) {
    const opMatch = fullReasoning.match(/Operational context indicates that\s+([^.]+)\./i);
    const barrierNoteMatch = fullReasoning.match(/Barrier analysis note:\s*([^.]+)\./i);
    if (opMatch && opMatch[1]) {
      const opText = opMatch[1].trim();
      return `${opText.charAt(0).toUpperCase() + opText.slice(1)}.`;
    }
    if (
      barrierNoteMatch &&
      barrierNoteMatch[1] &&
      !/no explicit barrier/i.test(barrierNoteMatch[1])
    ) {
      return `${barrierNoteMatch[1].trim()}.`;
    }
  }

  if (barrierStatus && barrierStatus !== 'Insufficient Information') {
    return `${barrierStatus} (${primaryHazard}).`;
  }
  if (rawStatement) {
    const firstLine = rawStatement.split(/[.\n]/)[0].trim();
    return firstLine.length > 140 ? `${firstLine.slice(0, 137)}...` : `${firstLine}.`;
  }
  return `${primaryHazard || 'Safety hazard'} requires immediate barrier verification.`;
}

/**
 * Shared structured REPORT ANALYSIS card used in both AIAnalysisView and FullAnalysisModal.
 */
export default function ReportAnalysisCard({
  riskScore = 0,
  primaryHazard = 'No specific hazard identified',
  detectedHazards = [],
  rootCause = '',
  correctiveActions = [],
  location = 'Unit 1',
  isAdmin = false,
  onOpenMap,
  headerRight = null
}) {
  const numericScore = Number.isFinite(Number(riskScore)) ? Number(riskScore) : 0;
  const severityLabel =
    numericScore > 66 ? 'High' :
    numericScore >= 33 ? 'Medium' : 'Low';
  const severityBadgeClass =
    severityLabel === 'High'
      ? 'bg-rose-100 text-rose-800 border-rose-300'
      : severityLabel === 'Medium'
      ? 'bg-amber-100 text-amber-800 border-amber-300'
      : 'bg-emerald-100 text-emerald-800 border-emerald-300';
  const riskBarColor =
    numericScore > 66
      ? 'bg-gradient-to-r from-orange-500 to-rose-600'
      : numericScore >= 33
      ? 'bg-gradient-to-r from-amber-400 to-orange-500'
      : 'bg-gradient-to-r from-emerald-400 to-teal-500';

  const actions = Array.isArray(correctiveActions) && correctiveActions.length > 0
    ? correctiveActions
    : ['Verify area controls and conduct immediate safety inspection.'];

  return (
    <div className="h-full rounded-2xl bg-white border-2 border-[#EAE6E1] hover:border-orange-200 p-4 sm:p-5 flex flex-col justify-between shadow-sm space-y-3.5 text-slate-800 animate-in fade-in duration-300 transition-colors">
      <div className="space-y-3">
        {/* Card Top Title: Centered Text-Width Red Badge */}
        <div className="relative flex items-center justify-center">
          <h3 className="inline-flex items-center justify-center py-1.5 px-5 rounded-xl bg-red-600 text-white text-sm sm:text-base font-black font-heading tracking-wider uppercase shadow-xs">
            REPORT ANALYSIS
          </h3>
          {headerRight && (
            <div className="absolute right-0 top-1/2 -translate-y-1/2">
              {headerRight}
            </div>
          )}
        </div>

        {/* Separated Interactive Blocks with Small Gaps */}
        <div className="space-y-2.5">
          {/* 1. Risk Score Block */}
          <div className="px-4 py-3 rounded-xl border border-stone-200/90 bg-[#FAF8F5]/80 hover:bg-white hover:border-orange-200 hover:shadow-xs transition-all duration-200 space-y-2">
            <div className="flex items-center justify-between gap-4">
              <span className="text-xs font-black uppercase tracking-wider text-[#FF5A36] font-heading">
                Risk Score
              </span>
              <span className={`text-lg sm:text-xl font-black font-mono ${
                numericScore > 66
                  ? 'text-rose-600'
                  : numericScore >= 33
                  ? 'text-amber-600'
                  : 'text-emerald-600'
              }`}>
                {numericScore} <span className="text-xs text-slate-400 font-semibold">/ 100</span>
              </span>
            </div>
            <div className="w-full h-1.5 rounded-full bg-stone-200/80 overflow-hidden">
              <div
                className={`h-full rounded-full ${riskBarColor} transition-all duration-700 ease-out`}
                style={{ width: `${Math.min(100, Math.max(4, numericScore))}%` }}
              />
            </div>
          </div>

          {/* 2. Severity Block */}
          <div className="px-4 py-2.5 rounded-xl border border-stone-200/90 bg-[#FAF8F5]/80 hover:bg-white hover:border-orange-200 hover:shadow-xs transition-all duration-200 flex items-center justify-between gap-4">
            <span className="text-xs font-black uppercase tracking-wider text-[#FF5A36] font-heading">
              Severity
            </span>
            <span className={`inline-flex items-center px-3 py-0.5 rounded-full text-xs font-black uppercase tracking-wide border transition-transform hover:scale-105 ${severityBadgeClass}`}>
              {severityLabel}
            </span>
          </div>

          {/* 3. Identified Hazard Block */}
          <div className="px-4 py-3 rounded-xl border border-stone-200/90 bg-[#FAF8F5]/80 hover:bg-white hover:border-orange-200 hover:shadow-xs transition-all duration-200 space-y-1.5">
            <div className="text-xs font-black uppercase tracking-wider text-[#FF5A36] font-heading">
              Identified Hazard
            </div>
            <div className="text-xs sm:text-sm font-bold text-slate-900">
              {primaryHazard}
            </div>
            {Array.isArray(detectedHazards) && detectedHazards.length > 1 && (
              <ul className="space-y-1 pt-0.5">
                {detectedHazards.slice(0, 2).map((hz, i) => (
                  <li key={i} className="text-xs text-slate-700 font-medium flex items-start gap-2">
                    <span className="w-1.5 h-1.5 rounded-full bg-rose-500 mt-1.5 shrink-0" />
                    <span>{hz}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>

          {/* 4. Root Cause Block (1-2 lines extracted from statement) */}
          <div className="px-4 py-3 rounded-xl border border-stone-200/90 bg-[#FAF8F5]/80 hover:bg-white hover:border-orange-200 hover:shadow-xs transition-all duration-200 space-y-1.5">
            <div className="text-xs font-black uppercase tracking-wider text-[#FF5A36] font-heading">
              Root Cause
            </div>
            <p className="text-xs sm:text-sm text-slate-800 font-semibold leading-snug line-clamp-2">
              {rootCause}
            </p>
          </div>

          {/* 5. Corrective Actions Block */}
          <div className="px-4 py-3 rounded-xl border border-stone-200/90 bg-[#FAF8F5]/80 hover:bg-white hover:border-orange-200 hover:shadow-xs transition-all duration-200 space-y-1.5">
            <div className="text-xs font-black uppercase tracking-wider text-[#FF5A36] font-heading">
              Corrective Actions
            </div>
            <ul className="space-y-1.5">
              {actions.map((ctrl, i) => (
                <li
                  key={i}
                  className="text-xs sm:text-sm text-slate-800 font-medium flex items-start gap-2.5 p-1 -mx-1 rounded-lg hover:bg-emerald-50/70 transition-colors"
                >
                  <span className="text-emerald-600 font-black mt-0.5">&bull;</span>
                  <span className="leading-snug">{ctrl}</span>
                </li>
              ))}
            </ul>
          </div>

          {/* 6. Location Block */}
          <div className="px-4 py-2.5 rounded-xl border border-stone-200/90 bg-[#FAF8F5]/80 hover:bg-white hover:border-orange-200 hover:shadow-xs transition-all duration-200 flex items-center justify-between gap-4">
            <span className="text-xs font-black uppercase tracking-wider text-[#FF5A36] font-heading shrink-0">
              Location
            </span>
            <div className="flex items-center gap-2 min-w-0">
              <MapPin className="w-3.5 h-3.5 text-[#FF5A36] shrink-0" />
              <span className="text-xs sm:text-sm font-bold text-slate-900 truncate">
                {location}
              </span>
              {isAdmin && onOpenMap && (
                <button
                  type="button"
                  onClick={onOpenMap}
                  className="px-2 py-0.5 rounded-md bg-orange-50 hover:bg-orange-100 border border-orange-200 text-[11px] font-bold text-[#FF5A36] shrink-0 cursor-pointer transition-colors"
                >
                  Map
                </button>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
