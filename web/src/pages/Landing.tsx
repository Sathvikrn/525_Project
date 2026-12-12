// Home: the story in one screen. Left: the hook and the two ways in (placement check or start from the top).
// Right: a live demo on a real test window: the person is jogging, the real CNN-LSTM agrees, and turning the
// gyroscope off flips its guess. Bottom: the journey map (three levels) so visitors see where they are going.
import { AnimatePresence, motion } from "framer-motion";
import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, STATIC } from "../api";
import { ArrowRight } from "../components/Icons";
import StickFigure from "../components/StickFigure";
import { ThemeToggle } from "../components/TopBar";
import { useApp } from "../state";

const DEMO = { run: "cnn_lstm__centralized__clients_35__full__seed_42", idx: 2983, subject: 12 };
type Infer = { probs: number[]; pred: number; true: number; activities: string[] };

export const STATIONS = [
  { id: "beginner", n: "1", title: "How a watch learns", who: "New to ML",
    does: ["Turn wrist motion into numbers", "Meet 4 models in plain words", "See how 35 watches train together"],
    act: "Walking" },
  { id: "intermediate", n: "2", title: "Inside the models", who: "Know the basics",
    does: ["The maths, one playground at a time", "Try the real trained models", "Break sensors, compare FedAvg vs FedProx"],
    act: "Jogging" },
  { id: "advanced", n: "3", title: "Make it yours", who: "Ready to code",
    does: ["Tune a model and copy one command", "Train on your own machine", "Plug in your own model"],
    act: "Kicking (Soccer)" },
];

function LiveDemo() {
  const [gyro, setGyro] = useState(true);
  const [res, setRes] = useState<Infer | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let alive = true;
    api<Infer>("/api/infer", { run_id: DEMO.run, idx: DEMO.idx, available: gyro ? ["watch_acc", "watch_gyro"] : ["watch_acc"] })
      .then((r) => alive && setRes(r), () => alive && setFailed(true));
    return () => { alive = false; };
  }, [gyro]);
  const acts = res?.activities ?? [];
  const guess = res ? acts[res.pred] : gyro ? "Jogging" : "Walking";
  const conf = res ? Math.max(...res.probs) : null;
  const right = res ? res.pred === res.true : gyro;
  const top = res ? res.probs.map((p, i) => ({ p, a: acts[i] })).sort((a, b) => b.p - a.p).slice(0, 3) : [];
  return (
    <div className="home-demo card">
      <div className="home-demo-figs">
        <div className="home-fig">
          <StickFigure activity="Jogging" size={128} watch={{ acc: true, gyro }} />
          <span className="home-fig-label">What person {DEMO.subject} is doing</span>
          <b>Jogging</b>
        </div>
        <div className="home-wire" aria-hidden>
          {[0, 1, 2].map((i) => (
            <motion.span key={i} className="home-packet" style={{ background: gyro ? "var(--accent-2)" : "var(--warn)" }}
              animate={{ x: [0, 64], opacity: [0, 1, 0] }} transition={{ duration: 1.4, repeat: Infinity, delay: i * .45 }} />
          ))}
          <span className="home-model">CNN-LSTM</span>
        </div>
        <div className={`home-fig guess ${right ? "ok" : "bad"}`}>
          <AnimatePresence mode="wait">
            <motion.div key={guess} initial={{ opacity: 0, scale: .9 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: .9 }}>
              <StickFigure activity={guess} size={128} color={right ? "var(--good)" : "var(--bad)"} showWatch={false} />
            </motion.div>
          </AnimatePresence>
          <span className="home-fig-label">What the model thinks</span>
          <b style={{ color: right ? "var(--good)" : "var(--bad)" }}>{guess}{conf != null && ` · ${(conf * 100).toFixed(0)}%`}</b>
        </div>
      </div>
      <div className="home-demo-ctrl">
        <span className="chip on">⌚ Accelerometer</span>
        <button className={`chip ${gyro ? "on" : "off"}`} onClick={() => setGyro((g) => !g)} aria-pressed={gyro}>
          🧭 Gyroscope {gyro ? "on" : "off"}
        </button>
        <span className="home-hint">{gyro ? "← tap to break the gyroscope" : "One lost sensor, and a confident model is now wrong."}</span>
      </div>
      {top.length > 0 && (
        <div className="home-bars">
          {top.map((t) => (
            <div key={t.a} className="home-bar">
              <span>{t.a}</span>
              <div><motion.i animate={{ width: `${t.p * 100}%` }} transition={{ type: "spring", stiffness: 120, damping: 20 }}
                style={{ background: t.a === "Jogging" ? "var(--good)" : "var(--text-3)" }} /></div>
              <em>{(t.p * 100).toFixed(1)}%</em>
            </div>
          ))}
        </div>
      )}
      <div className="home-foot">{failed ? "Could not load the prediction, so showing the known result."
        : STATIC ? "Real predictions from our trained CNN-LSTM on a real test recording, computed ahead of time."
        : "Live: a real checkpoint running on a real test recording."}</div>
    </div>
  );
}

export default function Landing() {
  const { site, read, nextUnread, placement, pages } = useApp();
  const nav = useNavigate();
  const [hover, setHover] = useState<string | null>(null);
  const fade = (d: number) => ({ initial: { opacity: 0, y: 14 }, animate: { opacity: 1, y: 0 }, transition: { delay: d, duration: .5, ease: [.22, .9, .3, 1] } });
  const started = read.size > 0 || !!placement;
  const count = (id: string) => pages.filter((p) => p.section === id).length;
  return (
    <main className="home">
      <header className="home-top">
        <span className="home-brand">⌚ {site?.title ?? "SensorDrop"}</span>
        <span className="home-course">{site?.course}</span>
        <span style={{ flex: 1 }} />
        <ThemeToggle />
      </header>

      <section className="home-hero">
        <div className="home-pitch">
          <motion.h1 {...fade(0)}>Your watch knows you're jogging.<br /><span>Until a sensor drops out.</span></motion.h1>
          <motion.p className="home-lead" {...fade(.1)}>
            Smartwatches turn off sensors to save battery, and no two people move alike. We trained four AI models on real
            wrist data to find out <b>which one you can still trust when that happens</b>, and whether they can learn
            from 35 people <b>without anyone's data leaving their wrist</b>.
          </motion.p>
          <motion.p className="home-lead small" {...fade(.16)}>Try the demo, then pick your way in.</motion.p>
          <motion.div className="home-cta" {...fade(.22)}>
            {started && nextUnread ? (
              <>
                <button className="btn primary big" onClick={() => nav(`/learn/${nextUnread.id}`)}>Continue: {nextUnread.title} <ArrowRight size={16} /></button>
                <button className="btn big" onClick={() => nav("/journey")}>Journey map</button>
              </>
            ) : (
              <>
                <button className="btn primary big" onClick={() => nav("/check")}>Find my level · 6 quick questions <ArrowRight size={16} /></button>
                <button className="btn big" onClick={() => nav("/journey")}>Start at the beginning</button>
              </>
            )}
          </motion.div>
          {site?.download && (
            <motion.p className="home-get" {...fade(.26)}>
              Want to retrain a model or add your own? <a href={site.download.repo} target="_blank" rel="noreferrer">Get the project on GitHub</a>
            </motion.p>
          )}
          <motion.div className="home-creators" {...fade(.3)}>{site?.creators?.join(" · ")}</motion.div>
        </div>
        <motion.div {...fade(.12)}><LiveDemo /></motion.div>
      </section>

      <motion.nav className="home-map" {...fade(.35)} aria-label="Journey map">
        {STATIONS.map((s, i) => (
          <div key={s.id} className="home-station-wrap">
            <button className={`home-station ${s.id} ${placement === s.id ? "placed" : ""}`}
              onMouseEnter={() => setHover(s.id)} onMouseLeave={() => setHover(null)} onFocus={() => setHover(s.id)} onBlur={() => setHover(null)}
              onClick={() => nav("/journey", { state: { level: s.id } })}>
              <span className="home-station-fig"><StickFigure activity={s.act} size={44} running={hover === s.id} ground={false} showWatch={false} color={`var(--${s.id})`} /></span>
              <span className="home-station-txt">
                <span className="home-station-n" style={{ color: `var(--${s.id})` }}>Level {s.n} · {s.who}</span>
                <b>{s.title}</b>
                <AnimatePresence initial={false} mode="wait">
                  {hover === s.id ? (
                    <motion.ul key="d" initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: "auto" }} exit={{ opacity: 0, height: 0 }}>
                      {s.does.map((d) => <li key={d}>{d}</li>)}
                    </motion.ul>
                  ) : (
                    <motion.span key="m" className="home-station-meta" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                      {count(s.id) || "…"} stops · about {Math.max(5, count(s.id) * 3)} min
                    </motion.span>
                  )}
                </AnimatePresence>
              </span>
            </button>
            {i < STATIONS.length - 1 && <span className="home-arrow" aria-hidden>→</span>}
          </div>
        ))}
      </motion.nav>
    </main>
  );
}
