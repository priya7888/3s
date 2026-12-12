import React, { useEffect, useRef } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import {
  X,
  ExternalLink,
  MapPin
} from 'lucide-react';
import { getRiskMarkerIcon } from './mapUtils';

export default function AdminNavigationModal({
  isOpen,
  onClose,
  incidentLocation,
  riskScore = 50,
  riskLevel = 'Medium Risk',
  incidentType = 'Near Miss'
}) {
  const mapContainerRef = useRef(null);
  const mapInstanceRef = useRef(null);

  const incLat = Number(incidentLocation?.latitude ?? 12.9716);
  const incLng = Number(incidentLocation?.longitude ?? 77.5946);
  const incName = incidentLocation?.name || 'Unit 1';
  const incAddress = incidentLocation?.address || incidentLocation?.name || 'Unit 1';

  useEffect(() => {
    if (!isOpen || !incidentLocation || !mapContainerRef.current) return;

    if (mapInstanceRef.current) {
      mapInstanceRef.current.remove();
      mapInstanceRef.current = null;
    }

    const map = L.map(mapContainerRef.current, {
      center: [incLat, incLng],
      zoom: 15,
      zoomControl: false
    });
    mapInstanceRef.current = map;

    L.control.zoom({ position: 'topright' }).addTo(map);

    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 19,
      attribution: '&copy; OpenStreetMap'
    }).addTo(map);

    const incMarker = L.marker([incLat, incLng], {
      icon: getRiskMarkerIcon(riskScore, false)
    }).addTo(map);

    incMarker.bindPopup(`
      <div style="font-family: sans-serif; font-size: 12px; padding: 4px;">
        <strong style="color: #EF4444; font-size: 13px;">📍 Submitted Location</strong>
        <div style="margin-top: 4px; font-weight: 700; color: #0f172a;">${incAddress || incName}</div>
        <div style="font-size: 11px; color: #475569; margin-top: 2px;">${incidentType} &bull; Score: ${riskScore}</div>
      </div>
    `).openPopup();

    const timer = setTimeout(() => {
      map.invalidateSize();
    }, 200);

    return () => {
      clearTimeout(timer);
      if (mapInstanceRef.current) {
        mapInstanceRef.current.remove();
        mapInstanceRef.current = null;
      }
    };
  }, [isOpen, incidentLocation, incLat, incLng, incAddress, incName, incidentType, riskScore]);

  if (!isOpen || !incidentLocation) return null;

  const googleMapsUrl = `https://www.google.com/maps/search/?api=1&query=${incLat},${incLng}`;

  return (
    <div className="fixed inset-0 z-[70] bg-slate-950/80 backdrop-blur-sm flex items-center justify-center p-2 sm:p-4 md:p-6 overflow-y-auto animate-in fade-in duration-200">
      <div className="bg-white rounded-3xl border-2 border-stone-200 shadow-2xl max-w-4xl w-full h-[88vh] max-h-[800px] flex flex-col overflow-hidden text-slate-800">

        {/* Top Header */}
        <div className="p-4 sm:p-5 bg-[#FAF8F5] border-b border-stone-200 flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-2xl bg-rose-100 border border-rose-300 text-rose-700 flex items-center justify-center shrink-0 shadow-2xs">
              <MapPin className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h3 className="text-base sm:text-lg font-black font-heading text-slate-900 tracking-tight leading-tight">
                  Submitted Incident Location
                </h3>
                <span className="px-2 py-0.5 rounded-md text-[10px] font-mono font-bold uppercase bg-rose-100 text-rose-800 border border-rose-200">
                  Reported Site Pin
                </span>
              </div>
              <p className="text-xs text-slate-500 font-semibold mt-0.5">
                {incAddress || incName}
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="w-9 h-9 rounded-xl bg-white hover:bg-slate-100 text-slate-400 hover:text-slate-700 border border-stone-200 flex items-center justify-center transition-all cursor-pointer"
            title="Close Map"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Map Viewport Area */}
        <div className="relative flex-1 w-full bg-slate-100 overflow-hidden min-h-[320px]">
          <div ref={mapContainerRef} className="w-full h-full" />
        </div>

        {/* Footer */}
        <div className="p-4 sm:p-5 bg-white border-t border-stone-200 flex flex-col sm:flex-row sm:items-center justify-between gap-3 shrink-0">
          <div className="text-xs text-slate-600 space-y-0.5">
            <div className="font-bold text-slate-900 flex items-center gap-1.5">
              <span>Location: {incAddress || incName}</span>
              <span className="px-2 py-0.2 rounded text-[10px] font-mono bg-rose-100 text-rose-700 font-bold">
                {riskLevel}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={onClose}
              className="px-4 py-2.5 rounded-xl border border-slate-300 hover:bg-slate-100 text-slate-700 font-bold text-xs uppercase tracking-wider transition-colors cursor-pointer"
            >
              Close
            </button>

            <a
              href={googleMapsUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="px-5 py-2.5 rounded-xl bg-gradient-to-r from-blue-600 via-indigo-600 to-blue-700 hover:opacity-95 text-white font-black text-xs sm:text-sm uppercase tracking-wider shadow-lg shadow-blue-500/25 flex items-center gap-2 cursor-pointer transition-all hover:scale-[1.01] active:scale-[0.99]"
            >
              <span>Open in Google Maps</span>
              <ExternalLink className="w-4 h-4 ml-0.5" />
            </a>
          </div>
        </div>

      </div>
    </div>
  );
}
