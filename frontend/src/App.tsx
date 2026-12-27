import { AudioWaveform, Disc3, Languages, Mic2, Moon, Music, Sun } from "lucide-react";
import { useEffect, useState } from "react";
import { BrowserRouter, NavLink, Navigate, Route, Routes } from "react-router-dom";
import { PlayerProvider, useAudioPlayer } from "./audio";
import { GlobalPlayerDock } from "./components/GlobalPlayerDock";
import type { Lang } from "./i18n";
import { STRINGS } from "./i18n";
import { KaraokePage } from "./pages/KaraokePage";
import { ProjectsPage } from "./pages/ProjectsPage";
import { StudioPage } from "./pages/StudioPage";
import { VoicesPage } from "./pages/VoicesPage";

function AppShell({
  theme,
  setTheme,
  lang,
  setLang,
}: {
  theme: "dark" | "light";
  setTheme: React.Dispatch<React.SetStateAction<"dark" | "light">>;
  lang: Lang;
  setLang: React.Dispatch<React.SetStateAction<Lang>>;
}) {
  const { currentTrack } = useAudioPlayer();
  const t = STRINGS[lang];

  const navLinkClass = (isActive: boolean) =>
    `vs-press px-2.5 sm:px-3 py-1.5 rounded-full text-xs sm:text-sm font-medium inline-flex items-center gap-1.5 whitespace-nowrap ${
      isActive ? "" : "opacity-75 hover:opacity-100"
    }`;

  return (
    <div className="min-h-dvh flex flex-col">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 vs-btn-primary px-4 py-2 text-xs"
      >
        Skip to content
      </a>

      <nav className="vs-frosted-nav sticky top-0 z-30">
        <div className="max-w-6xl mx-auto px-3 sm:px-5 h-14 flex items-center justify-between gap-2">
          <NavLink
            to="/projects"
            className="flex items-center gap-2 font-semibold tracking-tight shrink-0"
          >
            <span
              className="w-7 h-7 sm:w-8 sm:h-8 rounded-lg flex items-center justify-center shrink-0"
              style={{ backgroundColor: "var(--accent)", color: "var(--accent-ink)" }}
            >
              <Disc3 className="w-4 h-4" strokeWidth={2.2} />
            </span>
            <span className="text-sm sm:text-base hidden min-[420px]:inline">VocalStudio</span>
          </NavLink>

          <div className="flex items-center gap-1 sm:gap-1.5 min-w-0">
            <NavLink
              to="/projects"
              className={({ isActive }) => navLinkClass(isActive)}
              style={({ isActive }) => ({
                backgroundColor: isActive ? "var(--surface-soft)" : "transparent",
                color: isActive ? "var(--ink-primary)" : "var(--ink-secondary)",
              })}
            >
              <Music className="w-3.5 h-3.5 hidden sm:block" />
              {t.projects}
            </NavLink>

            <NavLink
              to="/karaoke"
              className={({ isActive }) => navLinkClass(isActive)}
              style={({ isActive }) => ({
                backgroundColor: isActive ? "var(--surface-soft)" : "transparent",
                color: isActive ? "var(--ink-primary)" : "var(--ink-secondary)",
              })}
            >
              <AudioWaveform className="w-3.5 h-3.5 hidden sm:block" />
              {t.karaoke}
            </NavLink>

            <NavLink
              to="/voices"
              className={({ isActive }) => navLinkClass(isActive)}
              style={({ isActive }) => ({
                backgroundColor: isActive ? "var(--surface-soft)" : "transparent",
                color: isActive ? "var(--ink-primary)" : "var(--ink-secondary)",
              })}
            >
              <Mic2 className="w-3.5 h-3.5 hidden sm:block" />
              {t.voices}
            </NavLink>

            <div
              aria-hidden="true"
              className="h-4 w-px mx-0.5 sm:mx-1 hidden min-[420px]:block"
              style={{ backgroundColor: "var(--border-hairline)" }}
            />

            <button
              type="button"
              onClick={() => setLang((l) => (l === "en" ? "vi" : "en"))}
              aria-label="Toggle language EN/VI"
              className="vs-btn-secondary px-2 sm:px-2.5 py-1.5 text-xs font-medium inline-flex items-center gap-1 shrink-0"
            >
              <Languages className="w-3.5 h-3.5 hidden sm:block" />
              {lang.toUpperCase()}
            </button>

            <button
              type="button"
              onClick={() => setTheme((cur) => (cur === "dark" ? "light" : "dark"))}
              aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
              className="vs-btn-secondary w-8 h-8 flex items-center justify-center shrink-0"
            >
              {theme === "dark" ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
            </button>
          </div>
        </div>
      </nav>

      <main
        id="main-content"
        className={`flex-1 max-w-6xl w-full mx-auto px-3.5 sm:px-5 py-6 sm:py-8 ${
          currentTrack ? "pb-32 sm:pb-28" : ""
        }`}
      >
        <Routes>
          <Route path="/" element={<Navigate to="/projects" replace />} />
          <Route path="/projects" element={<ProjectsPage t={t} />} />
          <Route path="/projects/:projectId" element={<StudioPage t={t} />} />
          <Route path="/karaoke" element={<KaraokePage t={t} />} />
          <Route path="/voices" element={<VoicesPage t={t} />} />
        </Routes>
      </main>

      <GlobalPlayerDock t={t} />
    </div>
  );
}

export function App() {
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    const saved = localStorage.getItem("vs-theme");
    return saved === "light" ? "light" : "dark";
  });
  const [lang, setLang] = useState<Lang>(() => {
    const saved = localStorage.getItem("vs-lang");
    return saved === "vi" ? "vi" : "en";
  });

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "dark") {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
    const metaTheme = document.querySelector('meta[name="theme-color"]');
    if (metaTheme) {
      metaTheme.setAttribute("content", theme === "dark" ? "#15171b" : "#f7f5f1");
    }
    localStorage.setItem("vs-theme", theme);
  }, [theme]);

  useEffect(() => {
    document.documentElement.lang = lang;
    localStorage.setItem("vs-lang", lang);
  }, [lang]);

  return (
    <BrowserRouter>
      <PlayerProvider>
        <AppShell theme={theme} setTheme={setTheme} lang={lang} setLang={setLang} />
      </PlayerProvider>
    </BrowserRouter>
  );
}
