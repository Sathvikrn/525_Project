// Animated stick figure doing one of the seven SIDDHA activities, with the smartwatch on its left wrist.
// Poses are computed every frame with simple forward kinematics (angles in degrees, 0 = straight down,
// positive = forward). One requestAnimationFrame clock drives every figure on the page.
import { useEffect, useState } from "react";

export type Activity =
  | "Walking" | "Jogging" | "Stairs" | "Sitting" | "Standing" | "Kicking (Soccer)" | "Dribbling (Basketball)" | "Idle";

export const ACTIVITY_EMOJI: Record<string, string> = {
  Walking: "🚶", Jogging: "🏃", Stairs: "🪜", Sitting: "🪑", Standing: "🧍", "Kicking (Soccer)": "⚽", "Dribbling (Basketball)": "🏀",
};

// ---------------------------------------------------------------- shared clock
const subs = new Set<(t: number) => void>();
let raf = 0;
function loop(now: number) {
  subs.forEach((f) => f(now / 1000));
  raf = subs.size ? requestAnimationFrame(loop) : 0;
}
const reduced = typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
export function useClock(running = true): number {
  const [t, setT] = useState(0.35);
  useEffect(() => {
    if (!running || reduced) return;
    subs.add(setT);
    if (!raf) raf = requestAnimationFrame(loop);
    return () => { subs.delete(setT); };
  }, [running]);
  return t;
}

// ---------------------------------------------------------------- poses
type Pose = {
  hipY: number; lean: number; bodyX?: number;
  lThigh: number; lShin: number; rThigh: number; rShin: number;
  lArm: number; lFore: number; rArm: number; rFore: number;
  ball?: { x: number; y: number; kind: "soccer" | "basket" };
};
const S = Math.sin;
const TAU = Math.PI * 2;

function pose(a: Activity, t: number): Pose {
  switch (a) {
    case "Walking": {
      const p = t * TAU * 0.9, s = S(p);
      return { hipY: 62 - Math.abs(Math.cos(p)) * 1.2, lean: 3,
        lThigh: 24 * s, lShin: -Math.max(0, -S(p + .6)) * 32, rThigh: -24 * s, rShin: -Math.max(0, S(p + .6)) * 32,
        lArm: -22 * s, lFore: 14, rArm: 22 * s, rFore: 14 };
    }
    case "Jogging": {
      const p = t * TAU * 1.5, s = S(p);
      return { hipY: 60 - Math.abs(Math.cos(p)) * 3, lean: 11,
        lThigh: 42 * s, lShin: -45 - Math.max(0, -S(p + .4)) * 50, rThigh: -42 * s, rShin: -45 - Math.max(0, S(p + .4)) * 50,
        lArm: -38 * s, lFore: 95, rArm: 38 * s, rFore: 95 };
    }
    case "Stairs": {
      const p = t * TAU * 0.7, s = S(p);
      return { hipY: 60 - Math.abs(S(p)) * 3, lean: 9,
        lThigh: 20 + 38 * Math.max(0, s), lShin: -70 * Math.max(0, s), rThigh: 20 + 38 * Math.max(0, -s), rShin: -70 * Math.max(0, -s),
        lArm: -18 * s, lFore: 25, rArm: 18 * s, rFore: 25 };
    }
    case "Sitting": {
      const b = S(t * TAU * 0.3);
      return { hipY: 74, lean: -4 + b, lThigh: 90, lShin: -90, rThigh: 86, rShin: -86,
        lArm: 18 + b * 2, lFore: 70 + 8 * S(t * TAU * 0.5), rArm: 14, rFore: 60 };
    }
    case "Standing": {
      const b = S(t * TAU * 0.35);
      return { hipY: 62, lean: b * 1.2, bodyX: b * .6, lThigh: 4, lShin: 0, rThigh: -4, rShin: 0,
        lArm: 8 + b * 2, lFore: 6, rArm: -8 - b * 2, rFore: 6 };
    }
    case "Kicking (Soccer)": {
      const c = (t * 0.8) % 1; // one kick per cycle
      const k = c < .45 ? -40 * S((c / .45) * Math.PI / 2) : c < .62 ? -40 + 120 * ((c - .45) / .17) : 80 * (1 - (c - .62) / .38);
      const shin = c < .45 ? -60 * (c / .45) : c < .62 ? -60 + 60 * ((c - .45) / .17) : 0;
      const bx = c < .55 ? 62 : 62 + (c - .55) * 120;
      const by = c < .55 ? 112 : 112 - S(((c - .55) / .45) * Math.PI) * 20;
      return { hipY: 62, lean: -k * .06, lThigh: -6, lShin: 0, rThigh: k, rShin: shin,
        lArm: -20 - k * .2, lFore: 20, rArm: 30 + k * .15, rFore: 20, ball: { x: bx, y: by, kind: "soccer" } };
    }
    case "Dribbling (Basketball)": {
      const p = (t * 1.6) % 1, d = S(p * Math.PI);
      return { hipY: 66, lean: 14, lThigh: 28, lShin: -28, rThigh: 8, rShin: -18,
        lArm: 35 + 20 * d, lFore: 10 + 30 * (1 - d), rArm: 10, rFore: 40,
        ball: { x: 0, y: 0, kind: "basket" } };
    }
    default:
      return { hipY: 62, lean: 0, lThigh: 4, lShin: 0, rThigh: -4, rShin: 0, lArm: 6, lFore: 4, rArm: -6, rFore: 4 };
  }
}

const rad = (d: number) => (d * Math.PI) / 180;
function seg(x: number, y: number, ang: number, len: number): [number, number] {
  return [x + Math.sin(rad(ang)) * len, y + Math.cos(rad(ang)) * len];
}

export type WatchState = { acc?: boolean; gyro?: boolean };

export default function StickFigure({
  activity = "Idle", size = 120, color = "var(--text)", running = true, watch = { acc: true, gyro: true },
  showWatch = true, phase = 0, speed = 1, ground = true, title,
}: {
  activity?: Activity | string; size?: number; color?: string; running?: boolean; watch?: WatchState;
  showWatch?: boolean; phase?: number; speed?: number; ground?: boolean; title?: string;
}) {
  const clock = useClock(running);
  const t = clock * speed + phase;
  const act = (activity as Activity) ?? "Idle";
  const p = pose(act, t);
  const hipX = 50 + (p.bodyX ?? 0);
  const hip: [number, number] = [hipX, p.hipY];
  const neck = seg(hip[0], hip[1], 180 + p.lean, 26);
  const head = seg(neck[0], neck[1], 180 + p.lean, 8);
  const shoulder = seg(hip[0], hip[1], 180 + p.lean, 23);
  const lKnee = seg(...hip, p.lThigh, 19), lFoot = seg(...lKnee, p.lThigh + p.lShin, 19);
  const rKnee = seg(...hip, p.rThigh, 19), rFoot = seg(...rKnee, p.rThigh + p.rShin, 19);
  const lElb = seg(...shoulder, p.lArm + p.lean, 14), lHand = seg(...lElb, p.lArm + p.lean + p.lFore, 13);
  const rElb = seg(...shoulder, p.rArm + p.lean, 14), rHand = seg(...rElb, p.rArm + p.lean + p.rFore, 13);
  const sw = 3.4;
  const line = (a: [number, number], b: [number, number], o = 1) =>
    <line x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke={color} strokeWidth={sw} strokeLinecap="round" opacity={o} />;
  const accOn = watch.acc !== false, gyroOn = watch.gyro !== false;
  const pulse = 0.5 + 0.5 * Math.sin(clock * 6);
  const moving = act === "Walking" || act === "Jogging";
  const groundShift = moving ? -((t * (act === "Jogging" ? 60 : 30)) % 20) : 0;
  const stairShift = act === "Stairs" ? (t * 0.7 % 1) * 12 : 0;

  let ball = null;
  if (p.ball?.kind === "soccer") {
    ball = <g><circle cx={p.ball.x} cy={p.ball.y} r={5} fill="var(--bg-elev)" stroke={color} strokeWidth={1.6} />
      <path d={`M${p.ball.x - 2} ${p.ball.y - 1.5} l2 -1.5 l2 1.5 l-.8 2.2 h-2.4z`} fill={color} /></g>;
  } else if (p.ball?.kind === "basket") {
    const c = (t * 1.6) % 1;
    const by = lHand[1] + 4 + (112 - lHand[1] - 4) * Math.sin(c * Math.PI);
    ball = <g><circle cx={lHand[0] + 1} cy={by} r={5} fill="#f08a3c" stroke={color} strokeWidth={1.2} />
      <line x1={lHand[0] - 4} y1={by} x2={lHand[0] + 6} y2={by} stroke={color} strokeWidth={.8} /></g>;
  }

  return (
    <svg viewBox="0 0 100 124" width={size} height={size * 1.24} role="img" aria-label={title ?? `Stick figure: ${act}`}
      style={{ overflow: "visible", display: "block" }}>
      {ground && <>
        {act === "Stairs" ? (
          <g transform={`translate(${-stairShift}, ${stairShift})`} stroke="var(--text-3)" strokeWidth={1.4} fill="none">
            <path d="M-10 128 h22 v-12 h22 v-12 h22 v-12 h22 v-12 h22 v-12 h22" />
          </g>
        ) : <line x1={4} y1={115} x2={96} y2={115} stroke="var(--border)" strokeWidth={1.4} />}
        {moving && [0, 1, 2, 3, 4, 5].map((i) => (
          <line key={i} x1={i * 20 + groundShift} y1={119} x2={i * 20 + 6 + groundShift} y2={119} stroke="var(--text-3)" strokeWidth={1.2} opacity={.6} />
        ))}
        {act === "Sitting" && <path d="M34 76 h30 M60 76 v39 M36 76 v39 M60 76 v-26" stroke="var(--text-3)" strokeWidth={2.2} fill="none" strokeLinecap="round" />}
      </>}
      {/* far limbs first (dimmer) */}
      {line(hip, rKnee, .55)}{line(rKnee, rFoot, .55)}
      {line(shoulder, rElb, .55)}{line(rElb, rHand, .55)}
      {line(hip, neck)}
      <circle cx={head[0]} cy={head[1]} r={7.5} fill="var(--bg-elev)" stroke={color} strokeWidth={sw} />
      {line(hip, lKnee)}{line(lKnee, lFoot)}
      {line(shoulder, lElb)}{line(lElb, lHand)}
      {ball}
      {showWatch && (
        <g>
          {(accOn || gyroOn) && <circle cx={lHand[0]} cy={lHand[1]} r={6 + pulse * 3} fill="none"
            stroke={accOn && gyroOn ? "var(--accent-2)" : "var(--warn)"} strokeWidth={1} opacity={0.6 - pulse * .4} />}
          <rect x={lHand[0] - 3.6} y={lHand[1] - 3.6} width={7.2} height={7.2} rx={1.8}
            fill={accOn && gyroOn ? "var(--accent-2)" : accOn || gyroOn ? "var(--warn)" : "var(--bad)"} stroke={color} strokeWidth={1} />
        </g>
      )}
    </svg>
  );
}
