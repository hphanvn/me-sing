import { AudioWaveform, Disc3, Languages, Mic2, Moon, Music, Sun } from "lucide-react";
import { useEffect, useState } from "react";
import { BrowserRouter, NavLink, Navigate, Route, Routes } from "react-router-dom";
import type { Lang } from "./i18n";
import { STRINGS } from "./i18n";
import { KaraokePage } from "./pages/KaraokePage";
import { ProjectsPage } from "./pages/ProjectsPage";
import { StudioPage } from "./pages/StudioPage";
import { VoicesPage } from "./pages/VoicesPage";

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
    localStorage.setItem("vs-theme", theme);
  }, [theme]);

  useEffect(() => {
    localStorage.setItem("vs-lang", lang);
  }, [lang]);

  const t = STRINGS[lang];

  return (
    <BrowserRouter>
      <div className="min-h-screen flex flex-col">
        <nav
          className="sticky top-0 z-30 border-b"
          style={{
            backgroundColor: "var(--card)",
            borderColor: "var(--border-hairline)",
          }}
        >
          <div className="max-w-6xl mx-auto px-3 sm:px-4 h-14 flex items-center justify-between gap-2">
            <NavLink to="/projects" className="flex items-center gap-2 font-semibold tracking-tight shrink-0">
              <span
                className="w-7 h-7 sm:w-8 sm:h-8 rounded-lg flex items-center justify-center shrink-0"
                style={{ backgroundColor: "var(--accent)", color: "var(--accent-ink)" }}
              >
                <Disc3 className="w-4 h-4" />
              </span>
              <span className="text-sm sm:text-base">VocalStudio</span>
            </NavLink>

            <div className="flex items-center gap-1 sm:gap-2 min-w-0">
              <NavLink
                to="/projects"
                className={({ isActive }) =>
                  `px-2.5 sm:px-3 py-1.5 rounded-full text-xs sm:text-sm font-medium inline-flex items-center gap-1.5 whitespace-nowrap transition-colors ${
                    isActive ? "" : "opacity-75 hover:opacity-100"
                  }`
                }
                style={({ isActive }) => ({
                  backgroundColor: isActive ? "var(--surface-soft)" : "transparent",
                })}
              >
                <Music className="w-3.5 h-3.5 hidden sm:block" />
                {t.projects}
              </NavLink>

              <NavLink
                to="/karaoke"
                className={({ isActive }) =>
                  `px-2.5 sm:px-3 py-1.5 rounded-full text-xs sm:text-sm font-medium inline-flex items-center gap-1.5 whitespace-nowrap transition-colors ${
                    isActive ? "" : "opacity-75 hover:opacity-100"
                  }`
                }
                style={({ isActive }) => ({
                  backgroundColor: isActive ? "var(--surface-soft)" : "transparent",
                })}
              >
                <AudioWaveform className="w-3.5 h-3.5 hidden sm:block" />
                {t.karaoke}
              </NavLink>

              <NavLink
                to="/voices"
                className={({ isActive }) =>
                  `px-2.5 sm:px-3 py-1.5 rounded-full text-xs sm:text-sm font-medium inline-flex items-center gap-1.5 whitespace-nowrap transition-colors ${
                    isActive ? "" : "opacity-75 hover:opacity-100"
                  }`
                }
                style={({ isActive }) => ({
                  backgroundColor: isActive ? "var(--surface-soft)" : "transparent",
                })}
              >
                <Mic2 className="w-3.5 h-3.5 hidden sm:block" />
                {t.voices}
              </NavLink>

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
                aria-label="Toggle Day/Dark theme"
                className="vs-btn-secondary w-8 h-8 flex items-center justify-center shrink-0"
              >
                {theme === "dark" ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
              </button>
            </div>
          </div>
        </nav>

        <main className="flex-1 max-w-6xl w-full mx-auto px-4 py-6">
          <Routes>
            <Route path="/" element={<Navigate to="/projects" replace />} />
            <Route path="/projects" element={<ProjectsPage t={t} />} />
            <Route path="/projects/:projectId" element={<StudioPage t={t} />} />
            <Route path="/karaoke" element={<KaraokePage t={t} />} />
            <Route path="/voices" element={<VoicesPage t={t} />} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  );
}
