// Small inline icon set (stroke icons, inherit currentColor).
type P = { size?: number };
const base = (size = 18) => ({ width: size, height: size, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor",
  strokeWidth: 2, strokeLinecap: "round" as const, strokeLinejoin: "round" as const });

export const MenuIcon = ({ size }: P) => <svg {...base(size)}><path d="M4 6h16M4 12h16M4 18h16" /></svg>;
export const CloseIcon = ({ size }: P) => <svg {...base(size)}><path d="M6 6l12 12M18 6L6 18" /></svg>;
export const SunIcon = ({ size }: P) => <svg {...base(size)}><circle cx="12" cy="12" r="4" /><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" /></svg>;
export const MoonIcon = ({ size }: P) => <svg {...base(size)}><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z" /></svg>;
export const InfoIcon = ({ size }: P) => <svg {...base(size)}><circle cx="12" cy="12" r="9" /><path d="M12 11v5M12 8h.01" /></svg>;
export const CodeIcon = ({ size }: P) => <svg {...base(size)}><path d="M8 7l-5 5 5 5M16 7l5 5-5 5" /></svg>;
export const LockIcon = ({ size }: P) => <svg {...base(size)}><rect x="5" y="11" width="14" height="10" rx="2" /><path d="M8 11V8a4 4 0 0 1 8 0v3" /></svg>;
export const CheckIcon = ({ size }: P) => <svg {...base(size)}><path d="M5 12.5l4.5 4.5L19 7.5" /></svg>;
export const ArrowRight = ({ size }: P) => <svg {...base(size)}><path d="M5 12h14M13 6l6 6-6 6" /></svg>;
export const ArrowLeft = ({ size }: P) => <svg {...base(size)}><path d="M19 12H5M11 6l-6 6 6 6" /></svg>;
export const PlayIcon = ({ size }: P) => <svg {...base(size)}><path d="M7 5l12 7-12 7z" fill="currentColor" /></svg>;
export const PauseIcon = ({ size }: P) => <svg {...base(size)}><path d="M8 5v14M16 5v14" /></svg>;
export const ResetIcon = ({ size }: P) => <svg {...base(size)}><path d="M4 12a8 8 0 1 0 2.3-5.6M4 4v4h4" /></svg>;
export const StepIcon = ({ size }: P) => <svg {...base(size)}><path d="M6 5l9 7-9 7zM18 5v14" /></svg>;
export const HomeIcon = ({ size }: P) => <svg {...base(size)}><path d="M3 11l9-7 9 7M5 9.5V20h5v-6h4v6h5V9.5" /></svg>;
export const MapIcon =({ size }: P) => <svg {...base(size)}><path d="M9 4L3 6v14l6-2 6 2 6-2V4l-6 2-6-2zM9 4v14M15 6v14" /></svg>;
export const CopyIcon = ({ size }: P) => <svg {...base(size)}><rect x="9" y="9" width="11" height="11" rx="2" /><path d="M5 15V5a2 2 0 0 1 2-2h8" /></svg>;
