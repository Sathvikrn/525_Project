// Debug access: a small "Have an access code?" link that opens a code box. The right code (DEBUG_CODE in
// state.tsx) unlocks every page without the placement check or the reading order. "Reset progress" in the
// menu turns it off again.
import { motion } from "framer-motion";
import { FormEvent, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useApp } from "../state";

export default function AccessCode({ goTo = "/journey" }: { goTo?: string | null }) {
  const { fullAccess, redeemCode } = useApp();
  const nav = useNavigate();
  const [open, setOpen] = useState(false);
  const [code, setCode] = useState("");
  const [bad, setBad] = useState(false);

  if (fullAccess) return <div className="access-code"><span className="pill access-on">Full access on (debug)</span></div>;

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (redeemCode(code)) { if (goTo) nav(goTo); }
    else setBad(true);
  };

  return (
    <div className="access-code">
      {!open ? (
        <button className="link-btn" onClick={() => setOpen(true)}>Have an access code?</button>
      ) : (
        <motion.form onSubmit={submit} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className={bad ? "bad" : ""}>
          <input autoFocus value={code} placeholder="Access code" aria-label="Access code"
            onChange={(e) => { setCode(e.target.value); setBad(false); }} />
          <button className="btn sm primary" type="submit">Unlock</button>
          <button className="btn sm ghost" type="button" onClick={() => { setOpen(false); setCode(""); setBad(false); }}>Cancel</button>
          {bad && <span className="access-err">That code isn't right.</span>}
        </motion.form>
      )}
    </div>
  );
}
