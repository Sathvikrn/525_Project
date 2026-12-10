// Placement check: six questions, one per screen, instant feedback. The score places the reader on the journey
// (0-2 Beginner, 3-4 Intermediate, 5-6 Advanced). Earlier levels stay open as optional review, so the journey
// only shows what is new to this reader.
import { AnimatePresence, motion } from "framer-motion";
import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { ArrowRight, CheckIcon } from "../components/Icons";
import AccessCode from "../components/AccessCode";
import StickFigure from "../components/StickFigure";
import { ThemeToggle } from "../components/TopBar";
import { Level, useApp } from "../state";

type Q = { level: Level; q: string; options: string[]; answer: number; why: string; art?: "jog" | "gyro" | "fl" | "conv" | "split" | "prox" };

export const QUESTIONS: Q[] = [
  { level: "beginner", art: "jog",
    q: "A watch records this wrist for 5 seconds. What does our model give back?",
    options: ["A step count", "One activity label, like \"Jogging\"", "The person's heart rate", "A GPS route"],
    answer: 1, why: "It's a classifier: 100 time steps × 6 sensor channels go in, a score for each of the 7 activities comes out." },
  { level: "beginner", art: "split",
    q: "We test on 8 people the models never saw during training. Why?",
    options: ["It makes training faster", "Their data is cleaner", "To check it works for a brand-new user", "The dataset forced us to"],
    answer: 2, why: "A model that only works on people it trained on is useless on a new watch owner. Unseen people are the honest test." },
  { level: "intermediate", art: "gyro",
    q: "The gyroscope stops working. How do our models still get an input of the right size?",
    options: ["They retrain from scratch", "Its 3 channels are set to zero by a mask", "They copy the accelerometer into its place", "The window is thrown away"],
    answer: 1, why: "A channel mask like [1,1,1,0,0,0] zeroes the missing sensor, so every model still sees a [100, 6] window." },
  { level: "intermediate", art: "fl",
    q: "In federated learning, what leaves each person's watch?",
    options: ["Their raw sensor recordings", "Their predictions", "Updated model weights", "Nothing at all"],
    answer: 2, why: "Each watch trains locally and sends only weights. The server averages them (FedAvg); recordings never move." },
  { level: "advanced", art: "prox",
    q: "FedProx adds  μ/2 · ‖w − w_global‖²  to each client's loss. What is it for?",
    options: ["It speeds up each local epoch", "It stops a client's model drifting far from the global one", "It encrypts the update", "It removes bad clients"],
    answer: 1, why: "People move differently (non-IID data). The proximal term pulls each local model back toward the shared one." },
  { level: "advanced", art: "conv",
    q: "A 1D convolution with kernel size 5, stride 1 and no padding reads a 100-step window. How many steps come out?",
    options: ["100", "96", "95", "20"],
    answer: 1, why: "Output length = 100 − 5 + 1 = 96. Padding of 2 would keep it at 100, which is what our models use." },
];
export const THRESHOLDS: { level: Level; min: number; label: string }[] = [
  { level: "beginner", min: 0, label: "Beginner" }, { level: "intermediate", min: 3, label: "Intermediate" }, { level: "advanced", min: 5, label: "Advanced" },
];
export function levelFor(score: number): Level {
  return [...THRESHOLDS].reverse().find((t) => score >= t.min)!.level;
}

function Art({ kind }: { kind?: Q["art"] }) {
  switch (kind) {
    case "jog": return <StickFigure activity="Jogging" size={110} />;
    case "gyro": return <StickFigure activity="Walking" size={110} watch={{ acc: true, gyro: false }} />;
    case "split": return (
      <div className="q-split">
        {[...Array(7)].map((_, i) => <StickFigure key={i} activity="Standing" size={30} ground={false} showWatch={false} phase={i * .3} />)}
        <span className="q-split-bar" />
        {[...Array(3)].map((_, i) => <StickFigure key={i} activity="Standing" size={30} ground={false} showWatch={false} color="var(--accent)" phase={i * .5} />)}
      </div>
    );
    case "fl": return (
      <div className="q-split">
        {["Walking", "Sitting", "Jogging"].map((a, i) => <StickFigure key={a} activity={a} size={52} phase={i} />)}
      </div>
    );
    case "prox": return (
      <svg viewBox="0 0 160 90" width={180}>
        <circle cx={80} cy={45} r={7} fill="var(--accent)" /><text x={80} y={74} textAnchor="middle" fontSize={10} fill="var(--text-2)">global</text>
        {[[30, 20], [135, 30], [40, 75], [125, 78]].map(([x, y], i) => (
          <motion.g key={i} animate={{ x: [0, (80 - x) * .45, 0], y: [0, (45 - y) * .45, 0] }} transition={{ duration: 2.4, repeat: Infinity }}>
            <circle cx={x} cy={y} r={5} fill="var(--warn)" /></motion.g>
        ))}
        {[[30, 20], [135, 30], [40, 75], [125, 78]].map(([x, y], i) => (
          <line key={`l${i}`} x1={80} y1={45} x2={x} y2={y} stroke="var(--warn)" strokeDasharray="3 3" opacity={.5} />
        ))}
      </svg>
    );
    case "conv": return (
      <svg viewBox="0 0 200 50" width={220}>
        {[...Array(20)].map((_, i) => <rect key={i} x={i * 10} y={18} width={9} height={14} rx={2} fill="var(--bg-sunk)" stroke="var(--border)" />)}
        <motion.rect y={14} width={50} height={22} rx={4} fill="none" stroke="var(--accent)" strokeWidth={2}
          animate={{ x: [0, 150, 0] }} transition={{ duration: 4, repeat: Infinity, ease: "linear" }} />
      </svg>
    );
    default: return null;
  }
}

export default function Check() {
  const nav = useNavigate();
  const { setPlacement, journey } = useApp();
  const [i, setI] = useState(0);
  const [picked, setPicked] = useState<(number | null)[]>(QUESTIONS.map(() => null));
  const done = i >= QUESTIONS.length;
  const score = picked.filter((p, k) => p === QUESTIONS[k].answer).length;
  const level = levelFor(score);
  const firstOf = (l: Level) => journey?.sections.find((s) => s.id === l)?.pages[0]?.id;

  const start = (l: Level) => {
    setPlacement(l, score);
    const id = firstOf(l);
    nav(id ? `/learn/${id}` : "/journey");
  };

  return (
    <main className="check">
      <header className="home-top">
        <button className="btn ghost sm" onClick={() => nav("/")}>← Home</button>
        <span style={{ flex: 1 }} />
        {!done && <div className="check-dots">{QUESTIONS.map((q, k) => (
          <span key={k} className={`dot ${k === i ? "now" : ""} ${picked[k] == null ? "" : picked[k] === q.answer ? "ok" : "bad"}`} />
        ))}</div>}
        <span style={{ flex: 1 }} />
        <ThemeToggle />
      </header>
      <AnimatePresence mode="wait">
        {!done ? (
          <motion.section key={i} className="check-card card" initial={{ opacity: 0, x: 40 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, x: -40 }}>
            <div className="check-art"><Art kind={QUESTIONS[i].art} /></div>
            <div className="check-body">
              <div className="check-kicker" style={{ color: `var(--${QUESTIONS[i].level})` }}>Question {i + 1} of {QUESTIONS.length}</div>
              <h2>{QUESTIONS[i].q}</h2>
              <div className="check-opts">
                {QUESTIONS[i].options.map((o, k) => {
                  const p = picked[i];
                  const state = p == null ? "" : k === QUESTIONS[i].answer ? "ok" : k === p ? "bad" : "dim";
                  return (
                    <button key={k} className={`check-opt ${state}`} disabled={p != null}
                      onClick={() => setPicked((a) => a.map((x, j) => (j === i ? k : x)))}>
                      <span className="check-letter">{"ABCD"[k]}</span>{o}
                    </button>
                  );
                })}
              </div>
              <div className="check-foot">
                {picked[i] != null ? (
                  <>
                    <motion.p initial={{ opacity: 0 }} animate={{ opacity: 1 }} className={picked[i] === QUESTIONS[i].answer ? "ok" : "bad"}>
                      <b>{picked[i] === QUESTIONS[i].answer ? "Right. " : "Not quite. "}</b>{QUESTIONS[i].why}
                    </motion.p>
                    <button className="btn primary" onClick={() => setI(i + 1)}>{i === QUESTIONS.length - 1 ? "See my level" : "Next"} <ArrowRight size={15} /></button>
                  </>
                ) : (
                  <>
                    <p className="muted">No pressure: this only decides where you start.</p>
                    <button className="btn ghost" onClick={() => setI(i + 1)}>I don't know, skip</button>
                  </>
                )}
              </div>
            </div>
          </motion.section>
        ) : (
          <motion.section key="result" className="check-card card result" initial={{ opacity: 0, scale: .96 }} animate={{ opacity: 1, scale: 1 }}>
            <div className="check-art">
              <StickFigure activity={level === "advanced" ? "Kicking (Soccer)" : level === "intermediate" ? "Jogging" : "Walking"} size={130} color={`var(--${level})`} />
            </div>
            <div className="check-body">
              <div className="check-kicker">You scored {score} / {QUESTIONS.length}</div>
              <h2>You start at <span style={{ color: `var(--${level})` }}>{THRESHOLDS.find((t) => t.level === level)!.label}</span></h2>
              <div className="thresh">
                {THRESHOLDS.map((t, k) => {
                  const end = THRESHOLDS[k + 1]?.min ?? QUESTIONS.length + 1;
                  return (
                    <div key={t.level} className={`thresh-seg ${t.level === level ? "on" : ""}`}
                      style={{ flex: end - t.min, background: t.level === level ? `var(--${t.level})` : undefined }}>
                      <span>{t.label}</span><em>{t.min}–{end - 1}</em>
                    </div>
                  );
                })}
                <motion.div className="thresh-pin" initial={{ left: 0 }} animate={{ left: `${((score + .5) / (QUESTIONS.length + 1)) * 100}%` }}
                  transition={{ type: "spring", stiffness: 80, damping: 14, delay: .2 }}>▼</motion.div>
              </div>
              <ul className="check-review">
                {QUESTIONS.map((q, k) => (
                  <li key={k} className={picked[k] === q.answer ? "ok" : "bad"}>
                    {picked[k] === q.answer ? <CheckIcon size={13} /> : "✕"} <span style={{ color: `var(--${q.level})` }}>●</span> {q.q.split(/[.?]/)[0]}
                  </li>
                ))}
              </ul>
              <p className="muted">
                {level === "beginner" ? "Perfect place to start: the whole story, with animations and no maths."
                  : `The ${level === "advanced" ? "Beginner and Intermediate levels are" : "Beginner level is"} unlocked as optional review, so you can skip what you know.`}
              </p>
              <div className="check-foot">
                <button className="btn primary big" onClick={() => start(level)}>Start {THRESHOLDS.find((t) => t.level === level)!.label} <ArrowRight size={15} /></button>
                {level !== "beginner" && <button className="btn" onClick={() => start("beginner")}>Start from the beginning anyway</button>}
                <button className="btn ghost" onClick={() => { setI(0); setPicked(QUESTIONS.map(() => null)); }}>Retake</button>
              </div>
            </div>
          </motion.section>
        )}
      </AnimatePresence>
      {!done && <AccessCode />}
    </main>
  );
}
