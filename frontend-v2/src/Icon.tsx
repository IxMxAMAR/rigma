// Inline SVG icons — action buttons get real icons; text glyphs had spotty
// coverage in Windows font fallback (the composer's ⊕ rendered as a thin
// crosshair). Status/telemetry keeps mono glyphs by design: actions are
// icons, machine chrome is text. All stroke currentColor, sized via props.
interface P {
  size?: number;
  className?: string;
}

const base = (size: number) => ({
  width: size,
  height: size,
  viewBox: "0 0 24 24",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 2,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
  "aria-hidden": true as const,
});

export const Attach = ({ size = 15, className }: P) => (
  <svg {...base(size)} className={className}>
    <path d="M21.44 11.05 12.25 20.24a6 6 0 0 1-8.49-8.49l8.57-8.57a4 4 0 1 1 5.66 5.66l-8.58 8.58a2 2 0 0 1-2.83-2.83l8.49-8.48" />
  </svg>
);

export const Copy = ({ size = 13, className }: P) => (
  <svg {...base(size)} className={className}>
    <rect x="9" y="9" width="13" height="13" rx="2" />
    <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
  </svg>
);

export const External = ({ size = 13, className }: P) => (
  <svg {...base(size)} className={className}>
    <path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6" />
    <path d="M15 3h6v6" />
    <path d="M10 14 21 3" />
  </svg>
);

export const Refresh = ({ size = 12, className }: P) => (
  <svg {...base(size)} className={className}>
    <path d="M21 12a9 9 0 1 1-2.64-6.36" />
    <path d="M21 3v6h-6" />
  </svg>
);

export const Edit = ({ size = 12, className }: P) => (
  <svg {...base(size)} className={className}>
    <path d="M17 3a2.85 2.83 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z" />
  </svg>
);

export const Close = ({ size = 12, className }: P) => (
  <svg {...base(size)} className={className}>
    <path d="M18 6 6 18" />
    <path d="m6 6 12 12" />
  </svg>
);

export const Download = ({ size = 13, className }: P) => (
  <svg {...base(size)} className={className}>
    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
    <path d="m7 10 5 5 5-5" />
    <path d="M12 15V3" />
  </svg>
);

export const Duplicate = ({ size = 13, className }: P) => (
  <svg {...base(size)} className={className}>
    <rect x="8" y="8" width="14" height="14" rx="2" />
    <path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2" />
  </svg>
);

export const Plus = ({ size = 14, className }: P) => (
  <svg {...base(size)} className={className}>
    <path d="M12 5v14M5 12h14" />
  </svg>
);

// Sidebar navigation: one line icon per surface, 1.75 stroke so they sit
// quieter than the action icons above.
const nav = (size: number) => ({ ...base(size), strokeWidth: 1.75 });

export const NavChat = ({ size = 16, className }: P) => (
  <svg {...nav(size)} className={className}>
    <path d="M21 12a8.5 8.5 0 0 1-12.3 7.6L4 20.5l1-4.4A8.5 8.5 0 1 1 21 12z" />
  </svg>
);

export const NavAutonomous = ({ size = 16, className }: P) => (
  <svg {...nav(size)} className={className}>
    <circle cx="12" cy="12" r="9" />
    <path d="m15.5 8.5-2 5-5 2 2-5z" />
  </svg>
);

export const NavModels = ({ size = 16, className }: P) => (
  <svg {...nav(size)} className={className}>
    <path d="M21 8 12 3 3 8v8l9 5 9-5z" />
    <path d="m3 8 9 5 9-5M12 13v8" />
  </svg>
);

export const NavEngine = ({ size = 16, className }: P) => (
  <svg {...nav(size)} className={className}>
    <path d="M4.9 18a8.5 8.5 0 1 1 14.2 0" />
    <path d="m12 14 3.5-4.5" />
    <circle cx="12" cy="14" r="1.2" />
  </svg>
);

export const NavMemory = ({ size = 16, className }: P) => (
  <svg {...nav(size)} className={className}>
    <path d="M6 3h12v18l-6-4-6 4z" />
  </svg>
);

export const NavSkills = ({ size = 16, className }: P) => (
  <svg {...nav(size)} className={className}>
    <path d="M2 5h6a4 4 0 0 1 4 4v11a3 3 0 0 0-3-3H2z" />
    <path d="M22 5h-6a4 4 0 0 0-4 4v11a3 3 0 0 1 3-3h7z" />
  </svg>
);

export const NavWorkflows = ({ size = 16, className }: P) => (
  <svg {...nav(size)} className={className}>
    <circle cx="6" cy="19" r="2" />
    <circle cx="18" cy="5" r="2" />
    <path d="M8 19h8.5a3.5 3.5 0 0 0 0-7h-9a3.5 3.5 0 0 1 0-7H16" />
  </svg>
);

export const NavSettings = ({ size = 16, className }: P) => (
  <svg {...nav(size)} className={className}>
    <path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12" />
    <circle cx="16" cy="6" r="2" />
    <circle cx="10" cy="12" r="2" />
    <circle cx="18" cy="18" r="2" />
  </svg>
);
