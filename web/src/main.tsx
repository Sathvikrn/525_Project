import "katex/dist/katex.min.css";
import "./styles.css";
import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter, HashRouter, Navigate, Outlet, Route, Routes } from "react-router-dom";
import { STATIC } from "./api";
import TopBar from "./components/TopBar";
import Check from "./pages/Check";
import Hub from "./pages/Hub";
import Landing from "./pages/Landing";
import LessonPage from "./pages/LessonPage";
import { AppProvider } from "./state";

// The hosted build uses /#/ addresses, so a reload or a shared link works on any static host.
const Router = STATIC ? HashRouter : BrowserRouter;

function JourneyLayout() {
  return (<><TopBar /><Outlet /></>);
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <AppProvider>
      <Router>
        <Routes>
          <Route path="/" element={<Landing />} />
          <Route path="/check" element={<Check />} />
          <Route element={<JourneyLayout />}>
            <Route path="/journey" element={<Hub />} />
            <Route path="/learn/:pageId" element={<LessonPage />} />
          </Route>
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Router>
    </AppProvider>
  </React.StrictMode>,
);
