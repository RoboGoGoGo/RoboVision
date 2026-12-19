"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, Bookmark, RefreshCw } from "lucide-react";
import { type Catalog } from "./types";
import { Choice, Empty, home, href, type Nav, type Params } from "./ui/shared";
import { Matches } from "./ui/matches";
import { Library } from "./ui/library";
import { Runs } from "./ui/runs";
import { CameraDemo } from "./ui/camera";
import { Scenes } from "./ui/scenes";
import { Controls } from "./ui/controls";
import { Episodes } from "./ui/episodes";

const STORAGE = "robovision.studio.saved.1";
const views = {
  library: "Library",
  matches: "Matches",
  runs: "Runs",
  scenes: "Scenes",
  camera: "Live camera",
  episodes: "VLA data",
  controls: "Controls",
};
const selection = (view: string): keyof typeof views =>
  Object.hasOwn(views, view) ? (view as keyof typeof views) : "library";
const params = () => Object.fromEntries(new URLSearchParams(location.search));

function useCatalog() {
  const [data, setData] = useState<Catalog>();
  const [live, setLive] = useState(true);
  const [offline, setOffline] = useState(false);
  const [checked, setChecked] = useState<Date>();
  const [loading, setLoading] = useState(false);
  const controller = useRef<AbortController | null>(null);
  const refresh = useCallback(async (force = false) => {
    if (controller.current && !force) return;
    controller.current?.abort();
    const next = new AbortController();
    controller.current = next;
    if (force) setLoading(true);
    const timeout = setTimeout(() => next.abort("timeout"), 18000);
    try {
      const r = await fetch("/api/catalog" + (force ? "?refresh=1" : ""), {
        signal: next.signal,
        cache: "no-cache",
      });
      if (!r.ok) throw new Error("Local catalog unavailable");
      const catalog: Catalog = await r.json();
      if (next.signal.aborted) return;
      setData((prev) => (prev?.revision === catalog.revision ? prev : catalog));
      setOffline(false);
      setChecked(new Date());
    } catch {
      if (!next.signal.aborted || next.signal.reason === "timeout")
        setOffline(true);
    } finally {
      clearTimeout(timeout);
      if (controller.current === next) {
        controller.current = null;
        setLoading(false);
      }
    }
  }, []);
  useEffect(() => {
    if (!live) return;
    const update = () => {
      if (!document.hidden) void refresh();
    };
    void refresh();
    const timer = window.setInterval(update, 8000);
    document.addEventListener("visibilitychange", update);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", update);
      controller.current?.abort();
      controller.current = null;
    };
  }, [refresh, live]);
  return { data, live, setLive, refresh, offline, checked, loading };
}

export function Studio() {
  const [query, setQuery] = useState<Params>({});
  const [saved, setSaved] = useState<string[]>([]);
  const [warning, setWarning] = useState(false);
  const { data, live, setLive, refresh, offline, checked, loading } =
    useCatalog();
  useEffect(() => {
    const sync = () => setQuery(params());
    sync();
    const bookmarks = () => {
      try {
        const items = JSON.parse(localStorage.getItem(STORAGE) ?? "[]");
        if (Array.isArray(items))
          setSaved(items.filter((k) => typeof k === "string"));
      } catch {
        setWarning(true);
      }
    };
    bookmarks();
    window.addEventListener("popstate", sync);
    window.addEventListener("storage", bookmarks);
    return () => {
      window.removeEventListener("popstate", sync);
      window.removeEventListener("storage", bookmarks);
    };
  }, []);
  const go: Nav = useCallback((change, options = {}) => {
    const next = href(params(), change, options.reset);
    if (next !== location.pathname + location.search) {
      if (options.replace) history.replaceState(null, "", next);
      else history.pushState(null, "", next);
      setQuery(params());
    }
    if (options.top) {
      window.scrollTo({ top: 0 });
      requestAnimationFrame(() =>
        document.getElementById("main")?.focus({ preventScroll: true }),
      );
    }
  }, []);
  const save = (id: string) => {
    const next = saved.includes(id)
      ? saved.filter((x) => x !== id)
      : [...saved, id];
    setSaved(next);
    try {
      localStorage.setItem(STORAGE, JSON.stringify(next));
    } catch {
      setWarning(true);
    }
  };
  const view = selection(query.view);
  const showSaved = view === "library" && query.saved === "1";
  const count = data?.scans.filter((s) => saved.includes(s.id)).length ?? 0;
  const primary =
    view === "library" || view === "matches" || view === "episodes";
  const detail = query.scan || query.scene || query.episode || query.control;
  useEffect(() => {
    if (!data) return;
    const item = detail
      ? [
          ...data.scans,
          ...data.episodes,
          ...data.scenes,
          ...data.discoveries,
        ].find((i) => i.id === detail)
      : undefined;
    document.title =
      (item?.name ?? (showSaved ? "Saved" : views[view])) +
      " · RoboVision Studio";
  }, [data, view, detail, showSaved]);
  const Panel = {
    library: Library,
    matches: Matches,
    runs: Runs,
    scenes: Scenes,
    camera: CameraDemo,
    episodes: Episodes,
    controls: Controls,
  }[view];
  const status = offline ? "Offline" : live ? "Live" : "Paused";
  return (
    <>
      <a className="skip" href="#main">
        Skip to content
      </a>
      <header className="top">
        <div className="shell bar">
          <a
            className="brand"
            href="/"
            onClick={(e) => {
              if (!e.metaKey && !e.ctrlKey && !e.shiftKey) {
                e.preventDefault();
                go({}, { reset: true, top: true });
              }
            }}
          >
            <img src="/vision.svg" width="34" height="34" alt="" />
            RoboVision
          </a>
          <nav aria-label="Studio">
            {(["library", "matches", "episodes"] as const)
              .filter(
                (key) =>
                  key !== "matches" ||
                  view === "matches" ||
                  data?.matches?.length,
              )
              .map((key) => (
                <a
                  key={key}
                  href={href({}, home(key))}
                  aria-current={key === view && !showSaved ? "page" : undefined}
                  onClick={(e) => {
                    if (e.ctrlKey || e.metaKey || e.shiftKey) return;
                    e.preventDefault();
                    go(home(key), { reset: true, top: true });
                  }}
                >
                  {views[key]}
                </a>
              ))}
            <Choice
              label="More tools"
              value={primary ? "" : view}
              options={["camera", "runs", "scenes", "controls"].map((key) => [
                key,
                views[selection(key)],
              ])}
              onChange={(key) =>
                go(home(selection(key)), { reset: true, top: true })
              }
            />
          </nav>
          <div className="bar-actions">
            <button
              className={"live " + status.toLowerCase()}
              onClick={() =>
                offline ? void refresh(true) : setLive((v) => !v)
              }
              aria-label={
                offline
                  ? "Reconnect"
                  : live
                    ? "Pause live updates"
                    : "Resume live updates"
              }
              aria-pressed={live}
              title={
                offline
                  ? "Retry the local connection"
                  : live
                    ? "Checking local files every 8 seconds. Click to pause."
                    : "Resume checking local files"
              }
            >
              <i className="dot" />
              {view === "camera" ? "Catalog · " : ""}
              {status}
            </button>
            <button
              className={"saved-nav" + (showSaved ? " saved" : "")}
              aria-pressed={showSaved}
              onClick={() =>
                go({ saved: !showSaved }, { reset: true, top: true })
              }
              title="Saved scans"
            >
              <Bookmark size={18} fill={showSaved ? "currentColor" : "none"} />
              <span>Saved</span>
              {count > 0 && <b>{count}</b>}
            </button>
          </div>
        </div>
      </header>
      <main id="main" className="shell" tabIndex={-1}>
        {warning && (
          <div className="alert">
            <AlertTriangle size={16} />
            Bookmarks are only available until you close this tab.
          </div>
        )}
        {data && offline && (
          <div className="alert" role="status">
            <AlertTriangle size={16} />
            Connection lost. Showing the last local snapshot.
            <button onClick={() => void refresh(true)}>Reconnect</button>
          </div>
        )}
        {data && data.warnings.length > 0 && (
          <details className="alert">
            <summary>
              {data.warnings.length} local folder
              {data.warnings.length > 1 ? "s" : ""} could not be indexed
            </summary>
            {data.warnings.map((s, i) => (
              <p key={i}>{s}</p>
            ))}
          </details>
        )}
        {data ? (
          <Panel
            data={data}
            go={go}
            query={query}
            saved={saved}
            save={save}
            live={live}
            checked={checked}
            loading={loading}
            refresh={() => void refresh(true)}
          />
        ) : offline ? (
          <Empty
            problem
            title="Studio couldn’t reach the local index"
            caption="Open Studio on localhost and check the configured folders."
            action="Reconnect"
            onClick={() => void refresh(true)}
          />
        ) : (
          <div className="loading" role="status">
            <RefreshCw className="spin" size={19} />
            Reading local results…
          </div>
        )}
      </main>
    </>
  );
}
