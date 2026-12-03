import { useEffect, useState } from "react";
import { NavLink, Route, Routes, useLocation } from "react-router-dom";
import { AnimatePresence, MotionConfig, motion } from "framer-motion";
import {
  Activity,
  Archive,
  BarChart3,
  BookOpen,
  BrainCircuit,
  Cpu,
  Gauge,
  History as HistoryIcon,
  LayoutDashboard,
  Map,
  Menu,
  MessagesSquare,
  Microscope,
  Server,
  Settings,
  SlidersHorizontal,
  Sparkles,
  Target,
  Timer,
  TrendingUp,
  Trophy,
  Workflow,
  X,
} from "lucide-react";
import { api } from "./api/client";
import type { Health } from "./api/types";
import { Badge } from "./components/ui";
import { useHardware } from "./hooks/useHardware";
import Overview from "./pages/Overview";
import Compiler from "./pages/Compiler";
import Fusion from "./pages/Fusion";
import KernelLab from "./pages/KernelLab";
import Autotuning from "./pages/Autotuning";
import Memory from "./pages/Memory";
import Benchmarks from "./pages/Benchmarks";
import Profiler from "./pages/Profiler";
import Monitor from "./pages/Monitor";
import Chat from "./pages/Chat";
import Inference from "./pages/Inference";
import History from "./pages/History";
import SettingsPage from "./pages/Settings";
import About from "./pages/About";
import Hardware from "./pages/Hardware";
import WhyWonLost from "./pages/WhyWonLost";
import Atlas from "./pages/Atlas";
import FailureLibrary from "./pages/FailureLibrary";
import PredictionLab from "./pages/PredictionLab";
import ImpactExplorer from "./pages/ImpactExplorer";

const NAV = [
  {
    group: "Observe",
    items: [
      { to: "/", label: "Command Center", icon: LayoutDashboard },
      { to: "/hardware", label: "Hardware & Environment", icon: Server },
      { to: "/monitor", label: "Runtime Monitor", icon: Activity },
      { to: "/history", label: "Optimization History", icon: HistoryIcon },
    ],
  },
  {
    group: "Build",
    items: [
      { to: "/compiler", label: "Compiler Studio", icon: Workflow },
      { to: "/fusion", label: "Fusion Explorer", icon: Sparkles },
      { to: "/lab", label: "Kernel Lab", icon: Microscope },
      { to: "/autotune", label: "Autotuning Center", icon: SlidersHorizontal },
    ],
  },
  {
    group: "Measure",
    items: [
      { to: "/benchmarks", label: "Benchmark Center", icon: BarChart3 },
      { to: "/profiler", label: "M/K/N Profiler", icon: Gauge },
      { to: "/memory", label: "Memory & Roofline", icon: Timer },
    ],
  },
  {
    group: "Analyze",
    items: [
      { to: "/chat", label: "Terminal Chatbot", icon: MessagesSquare },
      { to: "/inference", label: "Model Runtime", icon: BrainCircuit },
    ],
  },
  {
    group: "Research",
    items: [
      { to: "/why", label: "Why It Won or Lost", icon: Trophy },
      { to: "/atlas", label: "Experiment Atlas", icon: Map },
      { to: "/failures", label: "Failure Library", icon: Archive },
      { to: "/predictions", label: "Prediction Lab", icon: Target },
      { to: "/impact", label: "Impact Explorer", icon: TrendingUp },
    ],
  },
];

const UTIL = [
  { to: "/settings", label: "Settings", icon: Settings },
  { to: "/about", label: "About & Limits", icon: BookOpen },
];

function useHealth() {
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let alive = true;
    const load = async () => {
      try {
        const data = await api.get<Health>("/health");
        if (alive) {
          setHealth(data);
          setError(null);
        }
      } catch (err) {
        if (alive) setError(err instanceof Error ? err.message : String(err));
      }
    };
    load();
    const timer = window.setInterval(load, 8000);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, []);
  return { health, error };
}

export default function App() {
  const [open, setOpen] = useState(false);
  const { health } = useHealth();
  const { snapshot } = useHardware(15000);
  const location = useLocation();

  const hardware =
    snapshot?.devices.find((device) => device.device_id === snapshot.selection.selected_device) ?? null;
  const tritonStatus = snapshot?.capabilities.backends.triton_cuda?.status ?? null;

  useEffect(() => setOpen(false), [location.pathname]);

  const current = [...NAV.flatMap((group) => group.items), ...UTIL].find((item) => item.to === location.pathname);

  return (
    <MotionConfig reducedMotion="user">
    <div className="flex min-h-screen">
      <AnimatePresence>
        {open ? (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 z-30 bg-black/60 lg:hidden"
            onClick={() => setOpen(false)}
          />
        ) : null}
      </AnimatePresence>

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-64 shrink-0 flex-col border-r border-white/[0.06] bg-ink-900/85 px-3 py-5 backdrop-blur-2xl transition-transform lg:static lg:translate-x-0 ${
          open ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="flex items-center justify-between px-2">
          <NavLink to="/" className="flex items-center gap-2.5">
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-fable-500/15 ring-1 ring-inset ring-fable-400/30">
              <Cpu className="h-5 w-5 text-fable-300" />
            </span>
            <span>
              <span className="block text-sm font-semibold tracking-[0.22em] text-slate-100">FABLE</span>
              <span className="block whitespace-nowrap text-[11px] uppercase tracking-[0.08em] text-slate-500">Block-Level Execution</span>
            </span>
          </NavLink>
          <button className="text-slate-500 hover:text-slate-200 lg:hidden" onClick={() => setOpen(false)}>
            <X className="h-4 w-4" />
          </button>
        </div>

        <nav className="mt-6 flex-1 space-y-4 overflow-y-auto pb-3">
          {NAV.map((group) => (
            <div key={group.group}>
              <div className="px-3 pb-1.5 text-[11px] font-semibold uppercase tracking-[0.12em] text-slate-600">
                {group.group}
              </div>
              <div className="space-y-0.5">
                {group.items.map((item) => (
                  <NavLink
                    key={item.to}
                    to={item.to}
                    end={item.to === "/"}
                    className={({ isActive }) => `nav-item ${isActive ? "nav-item-active" : ""}`}
                  >
                    <item.icon className="h-4 w-4" />
                    {item.label}
                  </NavLink>
                ))}
              </div>
            </div>
          ))}
        </nav>

        <div className="space-y-0.5 border-t border-white/[0.06] pb-3 pt-3">
          {UTIL.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              className={({ isActive }) => `nav-item ${isActive ? "nav-item-active" : ""}`}
            >
              <item.icon className="h-4 w-4" />
              {item.label}
            </NavLink>
          ))}
        </div>

        <div className="glass-soft mx-1 px-3 py-2.5">
          <div className="flex items-center justify-between text-[11px] text-slate-500">
            <span>v{health?.fable_version ?? "—"}</span>
            <Badge tone={tritonStatus === "available" ? "good" : tritonStatus ? "warn" : "neutral"}>
              {snapshot ? `triton ${tritonStatus ?? "unknown"}` : "probing"}
            </Badge>
          </div>
          <div className="mt-1.5 truncate font-mono text-[11px] text-slate-400">
            {hardware?.name ?? (snapshot ? `selected: ${snapshot.selection.selected_device}` : "backend not probed")}
          </div>
          <div className="mt-0.5 truncate text-[11px] leading-tight text-slate-600">
            {snapshot
              ? `host: ${snapshot.deployment.execution_host} · ${snapshot.deployment.mode}`
              : "reading backend environment"}
          </div>
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex h-14 items-center justify-between border-b border-white/[0.06] bg-ink-950/70 px-4 backdrop-blur-xl sm:px-6">
          <div className="flex items-center gap-3">
            <button className="text-slate-400 hover:text-slate-100 lg:hidden" onClick={() => setOpen(true)}>
              <Menu className="h-5 w-5" />
            </button>
            <div>
              <div className="text-sm font-medium text-slate-200">{current?.label ?? "FABLE"}</div>
              <div className="text-[11px] uppercase tracking-[0.12em] text-slate-600">
                Fast Autonomous Block-Level Execution
              </div>
            </div>
          </div>
          <div className="flex items-center gap-2.5">
            <span className="flex items-center gap-1.5 rounded-full border border-white/10 px-2.5 py-1 text-[11px] font-medium text-slate-300">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  health?.status === "ok" ? "bg-emerald-400" : health ? "bg-amber-400" : "bg-slate-600"
                }`}
              />
              {health?.status ?? "connecting"}
            </span>
            <span className="hidden items-center gap-1.5 text-[11px] text-slate-400 sm:flex">
              <Cpu className="h-3 w-3 text-slate-600" />
              <span className="max-w-[200px] truncate font-mono">
                {hardware?.name ?? (snapshot ? snapshot.selection.selected_device : "backend not probed")}
              </span>
            </span>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1500px] flex-1 px-4 py-6 sm:px-6 lg:px-8">
          <Routes>
            <Route path="/" element={<Overview />} />
            <Route path="/hardware" element={<Hardware />} />
            <Route path="/compiler" element={<Compiler />} />
            <Route path="/fusion" element={<Fusion />} />
            <Route path="/lab" element={<KernelLab />} />
            <Route path="/autotune" element={<Autotuning />} />
            <Route path="/memory" element={<Memory />} />
            <Route path="/benchmarks" element={<Benchmarks />} />
            <Route path="/profiler" element={<Profiler />} />
            <Route path="/monitor" element={<Monitor />} />
            <Route path="/chat" element={<Chat />} />
            <Route path="/inference" element={<Inference />} />
            <Route path="/history" element={<History />} />
            <Route path="/why" element={<WhyWonLost />} />
            <Route path="/atlas" element={<Atlas />} />
            <Route path="/failures" element={<FailureLibrary />} />
            <Route path="/predictions" element={<PredictionLab />} />
            <Route path="/impact" element={<ImpactExplorer />} />
            <Route path="/settings" element={<SettingsPage />} />
            <Route path="/about" element={<About />} />
            <Route path="*" element={<Overview />} />
          </Routes>
        </main>
      </div>
    </div>
    </MotionConfig>
  );
}
