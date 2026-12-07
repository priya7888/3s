import React from 'react';

/**
 * ISO 7010 & ANSI Z535 Inspired Industrial Safety Pictograms
 * ----------------------------------------------------------
 * - Warning (Yellow #FACC15 / Black #111827)
 * - Danger & Prohibition (Red #DC2626 / White #FFFFFF / Black #111827)
 * - Mandatory Safety Instructions (Blue #1D4ED8 / White #FFFFFF)
 * - Emergency & Safe Conditions (Green #15803D / White #FFFFFF)
 */

const C = {
  yellow: '#FACC15',
  yellowDark: '#CA8A04',
  black: '#111827',
  red: '#DC2626',
  redDark: '#991B1B',
  blue: '#1D4ED8',
  green: '#15803D',
  white: '#FFFFFF',
  slate: '#334155'
};

/** ISO 7010 W-Series Warning Triangle Frame */
function WarningTriangle({ children }) {
  return (
    <g>
      <path
        d="M18 3.2 33.4 30.8a1.4 1.4 0 0 1-1.22 2.1H3.82a1.4 1.4 0 0 1-1.22-2.1L18 3.2Z"
        fill={C.yellow}
        stroke={C.black}
        strokeWidth="2.1"
        strokeLinejoin="round"
      />
      {children}
    </g>
  );
}

/** ISO 7010 P-Series Prohibition Circle Frame (optional slash behind or over) */
function ProhibitionCircle({ children, slashBehind = false }) {
  return (
    <g>
      <circle cx="18" cy="18" r="14.2" fill={C.white} stroke={C.red} strokeWidth="3.2" />
      {slashBehind && (
        <line x1="8.2" y1="8.2" x2="27.8" y2="27.8" stroke={C.red} strokeWidth="3" strokeLinecap="round" />
      )}
      {children}
      {!slashBehind && (
        <line x1="8.2" y1="8.2" x2="27.8" y2="27.8" stroke={C.red} strokeWidth="2.9" strokeLinecap="round" />
      )}
    </g>
  );
}

/** ISO 7010 M-Series Mandatory Instruction Blue Circle */
function MandatoryCircle({ children }) {
  return (
    <g>
      <circle cx="18" cy="18" r="14.8" fill={C.blue} stroke="#1E3A8A" strokeWidth="1.2" />
      {children}
    </g>
  );
}

/** ISO 7010 F-Series / ANSI Danger Solid Red Square */
function DangerSquare({ children }) {
  return (
    <g>
      <rect x="2.8" y="2.8" width="30.4" height="30.4" rx="4" fill={C.red} stroke={C.redDark} strokeWidth="1.2" />
      {children}
    </g>
  );
}

function renderPictogram(factorId) {
  switch (factorId) {
    // =========================================================================
    // 1. NEAR MISS (10 FACTORS)
    // =========================================================================
    case 'nm_slip_trip_fall':
      // ISO W011: Slipping person inside Yellow/Black warning triangle
      return (
        <WarningTriangle>
          <circle cx="20.5" cy="13.5" r="2.1" fill={C.black} />
          <path
            d="M19 16.5 14.2 21.8l4.5 2.4 1.6 5.2h-2.5l-1.2-3.9-4.6-2.4-2.8 4.4-2-.9 4-6.4 3.2-3.7-3.4-1.3.7-1.9 5.5 2c1.1.4 1.9 1.1 1.8 1.2Z"
            fill={C.black}
          />
          <path d="M10.5 29.8h15.5" stroke={C.black} strokeWidth="1.6" strokeLinecap="round" />
        </WarningTriangle>
      );

    case 'nm_work_height':
      // Worker climbing vertical industrial ladder inside Yellow/Black warning triangle
      return (
        <WarningTriangle>
          {/* Ladder */}
          <path d="M13 13v16.5M20 13v16.5M13 16.5h7M13 20.5h7M13 24.5h7M13 28h7" stroke={C.black} strokeWidth="1.7" strokeLinecap="round" />
          {/* Worker figure on ladder */}
          <circle cx="23.2" cy="14.5" r="1.9" fill={C.black} />
          <path d="M22.8 17.2v5.8l-2.4 4.8M22.8 18.6l-3.4-1.2M22.8 23l2.6 4.8" stroke={C.black} strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" />
        </WarningTriangle>
      );

    case 'nm_dropped_object':
      // ISO W035: Falling object / crate with motion lines above hard-hat target
      return (
        <WarningTriangle>
          <path d="M14.5 10.5v3.8M18 9.2v5.1M21.5 10.5v3.8" stroke={C.black} strokeWidth="1.5" strokeLinecap="round" />
          <rect x="13.5" y="15.5" width="9" height="6.8" rx="1" fill={C.black} transform="rotate(11 18 18.9)" />
          {/* Impact arrows */}
          <path d="M12 29.5h12" stroke={C.black} strokeWidth="1.8" strokeLinecap="round" />
          <path d="M15.5 25.5 13 29.5M20.5 25.5 23 29.5" stroke={C.black} strokeWidth="1.5" strokeLinecap="round" />
        </WarningTriangle>
      );

    case 'nm_vehicle_near_miss':
      // ISO W014: Forklift / industrial vehicle approaching pedestrian
      return (
        <WarningTriangle>
          {/* Forklift silhouette */}
          <path d="M9.5 26.5v-5.5l2-3.5h4.2v9H9.5Z" fill={C.black} />
          <path d="M16.8 14v12.5h4.2" stroke={C.black} strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" />
          <circle cx="11.2" cy="27.2" r="2" fill={C.yellow} stroke={C.black} strokeWidth="1.5" />
          <circle cx="15.2" cy="27.2" r="2" fill={C.yellow} stroke={C.black} strokeWidth="1.5" />
          {/* Pedestrian */}
          <circle cx="24.5" cy="19.2" r="1.6" fill={C.black} />
          <path d="M24.5 21.5v4.8l-1.5 2.5M24.5 26.3l1.5 2.5" stroke={C.black} strokeWidth="1.7" strokeLinecap="round" />
        </WarningTriangle>
      );

    case 'nm_moving_equip':
      // Interlocking industrial gears in motion inside Yellow/Black warning triangle
      return (
        <WarningTriangle>
          <circle cx="15.5" cy="24.2" r="4.2" fill="none" stroke={C.black} strokeWidth="2.4" />
          <circle cx="15.5" cy="24.2" r="1.4" fill={C.black} />
          <path d="M15.5 18.2v1.8M15.5 28.4v1.8M9.5 24.2h1.8M19.7 24.2h1.8M11.3 20l1.3 1.3M18.4 27.1l1.3 1.3M19.7 20l-1.3 1.3M12.6 27.1l-1.3 1.3" stroke={C.black} strokeWidth="1.7" strokeLinecap="round" />
          <circle cx="21.8" cy="17.2" r="2.6" fill="none" stroke={C.black} strokeWidth="2" />
          <path d="M21.8 13.3v1.3M21.8 19.8v1.3M17.9 17.2h1.3M24.4 17.2h1.3" stroke={C.black} strokeWidth="1.5" strokeLinecap="round" />
        </WarningTriangle>
      );

    case 'nm_equip_failure':
      // Fractured gear / broken machinery inside Yellow/Black warning triangle
      return (
        <WarningTriangle>
          <path d="M18 14.5a7 7 0 0 0-6.8 8.5l2.5-.5a4.5 4.5 0 0 1 4.3-5.5V14.5Z" fill={C.black} />
          <path d="M19.5 16.5v2.5a4.5 4.5 0 0 1-1.5 7.5v2.5a7 7 0 0 0 1.5-12.5Z" fill={C.black} />
          {/* Fracture crack */}
          <path d="M19 13.5 16.2 21l2.8 1.2-2.2 6.8" stroke={C.red} strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" />
        </WarningTriangle>
      );

    case 'nm_electrical':
      // ISO W012: Classic high-voltage lightning arrow in Yellow/Black warning triangle
      return (
        <WarningTriangle>
          <path
            d="M19.5 11.2 13.8 20.5h4.1l-2.1 7.8 6.8-9.8h-4.2l1.1-7.3Z"
            fill={C.black}
            stroke={C.black}
            strokeWidth="0.6"
            strokeLinejoin="round"
          />
        </WarningTriangle>
      );

    case 'nm_fire_explosion':
      // ISO W002: Detonating explosion burst in Red/White Danger square
      return (
        <DangerSquare>
          <path
            d="m18 6.5 2.4 5.8 5.9-3-2.6 5.8 6.3 1.4-5.4 3.5 4.1 5-6.2-1.1.3 6.2-4.8-4.2-4.8 4.2.3-6.2-6.2 1.1 4.1-5-5.4-3.5 6.3-1.4-2.6-5.8 5.9 3L18 6.5Z"
            fill={C.yellow}
            stroke={C.white}
            strokeWidth="1.1"
            strokeLinejoin="round"
          />
          <circle cx="18" cy="19" r="3.4" fill={C.white} />
        </DangerSquare>
      );

    case 'nm_gas_chemical_leak':
      // Leaking flanged industrial pipe with corrosive droplets & vapor plume
      return (
        <WarningTriangle>
          <rect x="9.5" y="17" width="6.5" height="3.8" fill={C.black} />
          <rect x="20" y="17" width="6.5" height="3.8" fill={C.black} />
          <rect x="15.5" y="15.4" width="1.8" height="7" fill={C.black} />
          <rect x="18.7" y="15.4" width="1.8" height="7" fill={C.black} />
          {/* Dripping leak droplet */}
          <path d="M18 23.2c-1.5 2-2.2 3.2-2.2 4.3a2.2 2.2 0 0 0 4.4 0c0-1.1-.7-2.3-2.2-4.3Z" fill={C.black} />
          {/* Gas spray puffs */}
          <path d="M14.5 13.8c1-1 2.2-1 3.5-1s2.5 0 3.5 1" stroke={C.black} strokeWidth="1.4" strokeLinecap="round" fill="none" />
        </WarningTriangle>
      );

    case 'nm_ptw_loto_issue':
      // Lockout / Tagout Padlock + Lockout Tag in Red/White Danger frame
      return (
        <DangerSquare>
          {/* Lockout Padlock */}
          <path d="M10.5 14.8v-3a4.5 4.5 0 0 1 9 0v3" stroke={C.white} strokeWidth="2.3" fill="none" strokeLinecap="round" />
          <rect x="8.5" y="14.8" width="13" height="10.2" rx="2" fill={C.white} />
          <circle cx="15" cy="19.5" r="1.4" fill={C.red} />
          <path d="M15 20.5v2.3" stroke={C.red} strokeWidth="1.6" strokeLinecap="round" />
          {/* LOTO Tag */}
          <rect x="22.8" y="13.5" width="7.2" height="11.5" rx="1" fill={C.yellow} stroke={C.white} strokeWidth="1.1" />
          <path d="M24.5 17h3.8M24.5 19.5h3.8M24.5 22h2.5" stroke={C.black} strokeWidth="1.3" strokeLinecap="round" />
        </DangerSquare>
      );

    // =========================================================================
    // 2. UNSAFE ACT (10 FACTORS)
    // =========================================================================
    case 'ua_ppe_not_used':
      // ISO M014: Mandatory Safety Helmet (Blue/White)
      return (
        <MandatoryCircle>
          <path
            d="M9.2 19.8c0-5 3.9-8.8 8.8-8.8s8.8 3.8 8.8 8.8H9.2Z"
            fill={C.white}
          />
          <rect x="16.4" y="9.8" width="3.2" height="6.8" rx="1.2" fill={C.white} />
          <path d="M7.5 20.2h21c.6 0 1 .5 1 1.1s-.4 1.1-1 1.1H7.5c-.6 0-1-.5-1-1.1s.4-1.1 1-1.1Z" fill={C.white} />
          <path d="M11.5 22.8c1.5 2.4 3.8 3.6 6.5 3.6s5-1.2 6.5-3.6" stroke={C.white} strokeWidth="1.6" fill="none" strokeLinecap="round" />
        </MandatoryCircle>
      );

    case 'ua_incorrect_ppe':
      // ISO M015: Mandatory High-Visibility Safety Vest (Blue/White)
      return (
        <MandatoryCircle>
          <path
            d="M11.8 9.2h3.1l3.1 4.4 3.1-4.4h3.1l3.4 5.2-2.6 2.1v10.3H11V16.5l-2.6-2.1 3.4-5.2Z"
            fill={C.white}
          />
          {/* High-vis reflective stripes */}
          <path d="M18 13.6v13.2" stroke={C.blue} strokeWidth="1.5" />
          <path d="M11 19h14M11 22.8h14" stroke={C.blue} strokeWidth="1.8" />
        </MandatoryCircle>
      );

    case 'ua_proc_not_followed':
      // ISO M002: Refer to Instruction Manual / SOP Document (Blue/White)
      return (
        <MandatoryCircle>
          <rect x="10.2" y="8.2" width="15.6" height="19.6" rx="1.8" fill={C.white} />
          <path d="M13.5 13h9M13.5 16.5h9M13.5 20h5.5" stroke={C.blue} strokeWidth="1.7" strokeLinecap="round" />
          {/* Exclamation warning badge */}
          <circle cx="22.5" cy="23.5" r="4.2" fill={C.red} stroke={C.white} strokeWidth="1.2" />
          <path d="M22.5 21.3v2.5" stroke={C.white} strokeWidth="1.5" strokeLinecap="round" />
          <circle cx="22.5" cy="25.3" r="0.7" fill={C.white} />
        </MandatoryCircle>
      );

    case 'ua_unsafe_op':
      // ISO Prohibition: Hand reaching into unguarded rotating machine gears
      return (
        <ProhibitionCircle>
          <circle cx="14.5" cy="19" r="4" fill="none" stroke={C.black} strokeWidth="2.4" />
          <path d="M14.5 13.5v1.6M14.5 22.9v1.6M9 19h1.6M18.4 19H20" stroke={C.black} strokeWidth="1.8" strokeLinecap="round" />
          {/* Hand */}
          <path d="M26 15.5h-5.8l-2 2.2h3.5l.8 2.2H26v-4.4Z" fill={C.black} />
        </ProhibitionCircle>
      );

    case 'ua_height_no_prot':
      // ISO Prohibition: Worker on unsecured tilted ladder without fall protection
      return (
        <ProhibitionCircle>
          <path d="M11.5 26 16.5 10M16.5 26 21.5 10" stroke={C.black} strokeWidth="1.9" strokeLinecap="round" />
          <path d="M15.2 14h5M14 18h5M12.8 22h5" stroke={C.black} strokeWidth="1.5" strokeLinecap="round" />
          {/* Person climbing */}
          <circle cx="22.8" cy="12.5" r="1.6" fill={C.black} />
          <path d="M22.5 14.8v4.8l-2 3.5" stroke={C.black} strokeWidth="1.8" strokeLinecap="round" />
        </ProhibitionCircle>
      );

    case 'ua_unsafe_manual_handling':
      // Ergonomic heavy lifting warning inside Yellow/Black triangle
      return (
        <WarningTriangle>
          <circle cx="14.2" cy="14.8" r="1.9" fill={C.black} />
          {/* Bent back lifting posture */}
          <path d="M14.2 17.2c2.8.8 4.4 2.4 5 4.8" stroke={C.black} strokeWidth="2.2" strokeLinecap="round" fill="none" />
          <path d="M14.2 17.5 12 22.5l-1.2 5.5M12 22.5l3.5 2.4-.8 3.2" stroke={C.black} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" fill="none" />
          {/* Heavy load box */}
          <rect x="19" y="21.5" width="6.8" height="6.5" rx="0.8" fill={C.black} />
        </WarningTriangle>
      );

    case 'ua_enter_restricted':
      // ISO P006: No Access for Unauthorized Persons (Red/White prohibition circle)
      return (
        <ProhibitionCircle>
          <circle cx="18" cy="11.8" r="2.2" fill={C.black} />
          <path
            d="M16.2 14.8h3.6l2.2 4.5-1.6.9-1.2-2.6v4.2l2.4 5.6-2 .8-1.8-4.5-1.8 4.5-2-.8 2.4-5.6v-4.2l-1.2 2.6-1.6-.9 2.2-4.5Z"
            fill={C.black}
          />
        </ProhibitionCircle>
      );

    case 'ua_enter_line_of_fire':
      // Danger Square: Trajectory impact arrow aimed at worker silhouette
      return (
        <DangerSquare>
          {/* Trajectory / strike vector */}
          <path d="M6 18h10.5" stroke={C.yellow} strokeWidth="2.6" strokeLinecap="round" />
          <path d="m14.2 13.8 4.8 4.2-4.8 4.2V13.8Z" fill={C.yellow} />
          {/* Worker in path */}
          <circle cx="24.8" cy="12" r="2.3" fill={C.white} />
          <path d="M21.5 15.6h6.6v6.2h-1.8v6.5h-3v-6.5h-1.8v-6.2Z" fill={C.white} />
        </DangerSquare>
      );

    case 'ua_under_load':
      // ISO Prohibition / Warning: Crane hook + suspended crate directly over worker
      return (
        <ProhibitionCircle slashBehind>
          <path d="M18 6.5v3" stroke={C.black} strokeWidth="1.9" />
          <path d="M18 9.5 12.5 12.8h11L18 9.5Z" fill={C.black} />
          <rect x="12" y="12.8" width="12" height="5.2" rx="0.8" fill={C.black} />
          {/* Worker beneath load */}
          <circle cx="18" cy="21" r="1.8" fill={C.black} />
          <path d="M14.5 27.5c.8-2.4 2-3.4 3.5-3.4s2.7 1 3.5 3.4Z" fill={C.black} />
        </ProhibitionCircle>
      );

    case 'ua_remove_guard':
      // ISO Prohibition: Removing protective machine guard over rotating blades
      return (
        <ProhibitionCircle>
          {/* Machine blade */}
          <circle cx="14.5" cy="18.5" r="4.8" fill={C.black} />
          <circle cx="14.5" cy="18.5" r="1.5" fill={C.white} />
          {/* Guard cover being pulled away */}
          <path d="M19.5 11.5h4.8v13h-4.8" stroke={C.black} strokeWidth="2.2" fill="none" strokeLinecap="round" strokeLinejoin="round" />
          <path d="M22.5 18h4.5" stroke={C.black} strokeWidth="1.8" strokeLinecap="round" />
        </ProhibitionCircle>
      );

    // =========================================================================
    // 3. UNSAFE CONDITION (10 FACTORS)
    // =========================================================================
    case 'uc_uneven_slippery_surface':
      // Uneven jagged floor + liquid slick puddle inside Yellow/Black warning triangle
      return (
        <WarningTriangle>
          {/* Uneven floor profile */}
          <path d="M8.5 27.5h6l2.2-3 2.5 3 2.2-1.8 6.1 1.8" stroke={C.black} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" fill="none" />
          {/* Liquid slick & droplets */}
          <ellipse cx="18" cy="21.5" rx="6.2" ry="1.8" fill={C.black} />
          <path d="M16 14.5c-1.2 1.5-1.7 2.4-1.7 3.2a1.7 1.7 0 0 0 3.4 0c0-.8-.5-1.7-1.7-3.2Z" fill={C.black} />
        </WarningTriangle>
      );

    case 'uc_poor_lighting':
      // Dim / faulty industrial light bulb inside Yellow/Black warning triangle
      return (
        <WarningTriangle>
          <path d="M18 14.2a4.6 4.6 0 0 0-3.2 7.9c.7.7 1.1 1.5 1.2 2.4h4c.1-.9.5-1.7 1.2-2.4a4.6 4.6 0 0 0-3.2-7.9Z" fill={C.black} />
          <rect x="16" y="25.5" width="4" height="2.6" rx="0.6" fill={C.black} />
          {/* Broken/dim filament slash */}
          <path d="m14.2 14.5 7.6 8.2" stroke={C.yellow} strokeWidth="1.9" strokeLinecap="round" />
        </WarningTriangle>
      );

    case 'uc_unsafe_access':
      // ISO W008-style: Stumbling on damaged/unrailed industrial steps
      return (
        <WarningTriangle>
          {/* Broken steps */}
          <path d="M9.5 28.5h4.2v-3.8h4.2v-3.8h4.2v-3.8h3.9" stroke={C.black} strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" fill="none" />
          {/* Missing handrail dashed indicator */}
          <path d="M9.5 21.5 21 12.2" stroke={C.red} strokeWidth="1.6" strokeDasharray="2.5 2" strokeLinecap="round" />
          <circle cx="14.5" cy="14.5" r="1.5" fill={C.black} />
        </WarningTriangle>
      );

    case 'uc_blocked_exit':
      // ISO E001 Emergency Exit (Green/White) obstructed by Red Danger block bar
      return (
        <g>
          <rect x="2.8" y="2.8" width="30.4" height="30.4" rx="4" fill={C.green} stroke="#14532D" strokeWidth="1.2" />
          {/* White Exit Doorway */}
          <rect x="7" y="6.5" width="12.5" height="23" fill={C.white} />
          {/* Green Running Person inside doorway */}
          <circle cx="14.5" cy="11.5" r="1.8" fill={C.green} />
          <path d="M13.5 14 10.5 17.5l1.2 1.2 2-1.8 1.2 3.2-3.2 4.5 1.8 1 2.6-3.8 1.8 3.8 1.9-.9-2.2-5-1.2-3.5 2.5 1.2.8-1.5-4.2-2.2Z" fill={C.green} />
          {/* Red Obstruction Bar / Blocked Symbol */}
          <rect x="21" y="13.5" width="9.5" height="16" rx="1.2" fill={C.red} stroke={C.white} strokeWidth="1.2" />
          <path d="m23.2 18.5 5 5M28.2 18.5l-5 5" stroke={C.white} strokeWidth="2" strokeLinecap="round" />
        </g>
      );

    case 'uc_exposed_wiring':
      // Red/White Danger Square: Stripped cable with bare splayed copper strands & arc spark
      return (
        <DangerSquare>
          {/* Insulated cable jacket */}
          <rect x="5" y="15.2" width="10.5" height="5.6" rx="1" fill={C.white} />
          {/* Exposed bare wire strands */}
          <path d="M15.5 16.5 22 13M15.5 18h7.5M15.5 19.5 22 23" stroke={C.yellow} strokeWidth="2" strokeLinecap="round" />
          {/* Electrical arc flash */}
          <path d="M27.5 9.5 23.5 16h3.2l-2 6.5 5-7h-3l.8-6Z" fill={C.yellow} stroke={C.white} strokeWidth="0.7" />
        </DangerSquare>
      );

    case 'uc_fire_hazard':
      // ISO F001: Red/White Fire Extinguisher + Flame
      return (
        <DangerSquare>
          {/* Extinguisher cylinder */}
          <rect x="10.5" y="12.5" width="9" height="15.5" rx="2.8" fill={C.white} />
          <path d="M15 12.5V9.2h5.2" stroke={C.white} strokeWidth="2" strokeLinecap="round" />
          <path d="M12.5 9.2h4" stroke={C.white} strokeWidth="2" strokeLinecap="round" />
          {/* Discharge nozzle hose */}
          <path d="M13 10.5c-2.8.4-4 2.5-4 6v4.5" stroke={C.white} strokeWidth="1.8" fill="none" strokeLinecap="round" />
          {/* Nozzle horn */}
          <path d="M20.2 9.2 24.5 7.5v3.5l-4.3-1.8Z" fill={C.white} />
          {/* Flame icon on right */}
          <path d="M26 16c1.5 2.2 2.8 3.6 2.8 5.6a2.8 2.8 0 0 1-5.6 0c0-1.6 1.2-3 2.8-5.6Z" fill={C.yellow} />
        </DangerSquare>
      );

    case 'uc_gas_leak':
      // Pressurized gas cylinder releasing vapor cloud inside Yellow/Black warning triangle
      return (
        <WarningTriangle>
          <rect x="11.5" y="16.5" width="6.5" height="12" rx="2.6" fill={C.black} />
          <rect x="13.5" y="13.8" width="2.5" height="2.7" fill={C.black} />
          <path d="M16 15h3.5" stroke={C.black} strokeWidth="1.6" strokeLinecap="round" />
          {/* Escaping gas cloud */}
          <path d="M20.5 14.5c2 0 3.2 1 3.2 2.4s-1.2 2.4-3.2 2.4" stroke={C.black} strokeWidth="1.7" fill="none" strokeLinecap="round" />
          <path d="M21 21c1.8 0 2.8.8 2.8 2s-1 2-2.8 2" stroke={C.black} strokeWidth="1.5" fill="none" strokeLinecap="round" />
        </WarningTriangle>
      );

    case 'uc_oil_chemical_spill':
      // Tipped chemical drum spilling onto puddle inside Yellow/Black warning triangle
      return (
        <WarningTriangle>
          {/* Tipped drum */}
          <path d="m11 18.5 5-5.2 4.8 4.6-5 5.2L11 18.5Z" fill={C.black} />
          {/* Flowing spill stream & puddle */}
          <path d="M19.5 20.5c1.5 1.8 2.5 3.5 2.5 4.8h-5c0-1.3 1-3 2.5-4.8Z" fill={C.black} />
          <ellipse cx="19.5" cy="27.2" rx="6.2" ry="1.6" fill={C.black} />
        </WarningTriangle>
      );

    case 'uc_unprot_machinery':
      // ISO W024 / W025: Exposed rotating saw/gear teeth inside Yellow/Black warning triangle
      return (
        <WarningTriangle>
          <path
            d="m18 13 1.7 3.1 3.5-.6-.5 3.5 3.1 1.7-2.6 2.3 1.7 3.1-3.4.5-.6 3.4-2.9-1.9-2.9 1.9-.6-3.4-3.4-.5 1.7-3.1-2.6-2.3 3.1-1.7-.5-3.5 3.5.6L18 13Z"
            fill={C.black}
          />
          <circle cx="18" cy="21.5" r="2.6" fill={C.yellow} />
        </WarningTriangle>
      );

    case 'uc_missing_barricade_sign':
      // Striped industrial safety barricade barrier + missing/alert indicator
      return (
        <g>
          {/* Top barricade rail with Red/White hazard chevrons */}
          <rect x="3" y="9" width="30" height="8" rx="1.5" fill={C.white} stroke={C.red} strokeWidth="1.8" />
          <path d="M7.5 9.5 4 16.5h4l3.5-7h-4ZM16.5 9.5 13 16.5h4l3.5-7h-4ZM25.5 9.5 22 16.5h4l3.5-7h-4Z" fill={C.red} />
          {/* Support legs */}
          <path d="M8.5 17v13M27.5 17v13M6 30h5M25 30h5" stroke={C.slate} strokeWidth="2.4" strokeLinecap="round" />
          {/* Small yellow caution badge */}
          <path d="m18 19.5 5 8.5H13l5-8.5Z" fill={C.yellow} stroke={C.black} strokeWidth="1.3" strokeLinejoin="round" />
          <path d="M18 22.8v2.2" stroke={C.black} strokeWidth="1.4" strokeLinecap="round" />
          <circle cx="18" cy="26.5" r="0.6" fill={C.black} />
        </g>
      );

    default:
      return (
        <WarningTriangle>
          <path d="M18 14.5v8.5" stroke={C.black} strokeWidth="2.4" strokeLinecap="round" />
          <circle cx="18" cy="26.8" r="1.4" fill={C.black} />
        </WarningTriangle>
      );
  }
}

export default function SafetyFactorIcon({ factorId }) {
  return (
    <svg
      viewBox="0 0 36 36"
      className="w-8 h-8 sm:w-8 sm:h-8 shrink-0 drop-shadow-[0_1px_1px_rgba(15,23,42,0.12)]"
      aria-hidden="true"
    >
      {renderPictogram(factorId)}
    </svg>
  );
}
