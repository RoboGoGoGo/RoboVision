import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import {
  AlertCircle,
  ArrowLeft,
  Bookmark,
  Camera,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Copy,
  FileQuestion,
  LoaderCircle,
  Search,
  X,
} from "lucide-react";
import { percent, quality, type Catalog, type Selection } from "../types";

export type Params = Record<string, string>;
export type Patch = Record<
  string,
  string | number | boolean | undefined | null
>;
export type Nav = (
  change: Patch,
  options?: { reset?: boolean; replace?: boolean; top?: boolean },
) => void;
export type PageProps = {
  live: boolean;
  checked?: Date;
  loading: boolean;
  refresh: () => void;
  data: Catalog;
  query: Params;
  go: Nav;
  saved: string[];
  save: (id: string) => void;
};
export function href(query: Params, patch: Patch, reset = false) {
  const q = new URLSearchParams(reset ? {} : query);
  for (const [k, v] of Object.entries(patch)) {
    if (v === null || v === undefined || v === false || v === "") q.delete(k);
    else q.set(k, v === true ? "1" : String(v));
  }
  return "/" + (q.size ? "?" + q : "");
}
export function home(view: Selection): Patch {
  return { view: view === "library" ? null : view };
}
export function plural(n: number, one: string, many = one + "s") {
  return n.toLocaleString("en-US") + " " + (n === 1 ? one : many);
}
export function useDetails<T>(id: string, version?: number) {
  const [data, setData] = useState<T>();
  const [error, setError] = useState(false);
  const [tick, setTick] = useState(0);
  useEffect(() => {
    const ctrl = new AbortController();
    setError(false);
    setData(undefined);
    fetch("/api/item/" + encodeURIComponent(id), {
      signal: ctrl.signal,
      cache: "no-store",
    })
      .then(async (res) => {
        if (!res.ok) throw new Error("Unavailable");
        const result = await res.json();
        if (!ctrl.signal.aborted) setData(result);
      })
      .catch(() => {
        if (!ctrl.signal.aborted) setError(true);
      });
    return () => ctrl.abort();
  }, [id, tick, version]);
  return { data, error, retry: () => setTick((x) => x + 1) };
}

export function Busy({ children = "Loading…" }: { children?: ReactNode }) {
  return (
    <div className="busy" role="status">
      <LoaderCircle className="spin" size={22} />
      {children}
    </div>
  );
}
export function Empty({
  title,
  caption,
  action,
  onClick,
  problem = false,
}: {
  title: string;
  caption?: string;
  action?: string;
  onClick?: () => void;
  problem?: boolean;
}) {
  const Icon = problem ? AlertCircle : FileQuestion;
  return (
    <div className="empty" role="status">
      <Icon size={32} />
      <h2>{title}</h2>
      {caption && <p>{caption}</p>}
      {action && (
        <button className="btn" onClick={onClick}>
          {action}
        </button>
      )}
    </div>
  );
}
export function DataError({ retry }: { retry: () => void }) {
  return (
    <Empty
      title="Couldn’t read the local files"
      caption="Check that the export finished and the files match their checksums."
      problem
      action="Try again"
      onClick={retry}
    />
  );
}
export function QueryInput({
  value,
  onChange,
  label,
}: {
  value: string;
  onChange: (value: string) => void;
  label: string;
}) {
  const ref = useRef<HTMLInputElement>(null);
  const [narrow, setNarrow] = useState(false);
  useEffect(() => {
    const media = matchMedia("(max-width:680px)");
    const sync = () => setNarrow(media.matches);
    sync();
    media.addEventListener("change", sync);
    return () => media.removeEventListener("change", sync);
  }, []);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (
        e.key !== "/" ||
        e.ctrlKey ||
        e.metaKey ||
        e.altKey ||
        editing(e.target) ||
        document.querySelector("dialog[open]")
      )
        return;
      e.preventDefault();
      ref.current?.focus();
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);
  return (
    <div className="search">
      <Search size={20} />
      <input
        ref={ref}
        type="search"
        placeholder={
          narrow
            ? label.split(",")[0].split(" or ")[0].replace(/…$/, "") + "…"
            : label
        }
        aria-label={label.replace(/…$/, "")}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Escape") {
            e.preventDefault();
            if (value) onChange("");
            else ref.current?.blur();
          }
        }}
      />
      {value ? (
        <button
          className="icon"
          aria-label="Clear search"
          onClick={() => {
            onChange("");
            ref.current?.focus();
          }}
        >
          <X size={17} />
        </button>
      ) : (
        <kbd>/</kbd>
      )}
    </div>
  );
}
export function Choice({
  label,
  value,
  onChange,
  options,
  icon,
  className = "",
}: {
  label: string;
  value: string;
  onChange: (next: string) => void;
  options: [string, string][];
  icon?: ReactNode;
  className?: string;
}) {
  return (
    <label className={"choice " + className}>
      {icon}
      <span>{options.find(([v]) => v === value)?.[1] ?? label}</span>
      <ChevronDown size={14} />
      <select
        aria-label={label}
        value={value}
        onChange={(e) => onChange(e.target.value)}
      >
        {!options.some(([v]) => v === value) && (
          <option hidden disabled value={value}>
            {label}
          </option>
        )}
        {options.map(([v, k]) => (
          <option key={v} value={v}>
            {k}
          </option>
        ))}
      </select>
    </label>
  );
}
export function Segments<T extends string>({
  label,
  options,
  value,
  onChange,
  compact = false,
}: {
  label: string;
  options: readonly (readonly [T, string, ReactNode?])[];
  value: T;
  onChange: (v: T) => void;
  compact?: boolean;
}) {
  return (
    <div
      className={"segments" + (compact ? " compact" : "")}
      role="group"
      aria-label={label}
    >
      {options.map(([v, name, icon]) => (
        <button
          key={v}
          title={name}
          aria-label={name}
          aria-pressed={value === v}
          onClick={() => onChange(v)}
        >
          {icon}
          {(!compact || !icon) && name}
        </button>
      ))}
    </div>
  );
}
export function BookmarkButton({
  id,
  saved,
  save,
  name,
  showLabel = false,
}: { id: string; name: string; showLabel?: boolean } & Pick<
  PageProps,
  "saved" | "save"
>) {
  const active = saved.includes(id);
  const action = active ? "Unsave" : "Save";
  return (
    <button
      className={(showLabel ? "btn" : "icon mark") + (active ? " saved" : "")}
      aria-pressed={active}
      aria-label={
        showLabel && active
          ? "Saved " + name + " · remove bookmark"
          : action + " " + name
      }
      title={action + " " + name}
      onClick={() => save(id)}
    >
      <Bookmark
        size={showLabel ? 17 : 16}
        fill={active ? "currentColor" : "none"}
      />
      {showLabel && (active ? "Saved" : "Save")}
    </button>
  );
}
export function Score({
  value,
  digits = 0,
}: {
  value: number | null;
  digits?: number;
}) {
  const text = quality(value);
  const hint =
    text +
    (value === null
      ? ""
      : " · " +
        percent(value, 1) +
        " median silhouette IoU on held-out frames");
  return (
    <span className="score" data-grade={text} title={hint} aria-label={hint}>
      <i className="dot" />
      {percent(value, digits)}
    </span>
  );
}
export function Dialog({
  title,
  children,
  close,
}: {
  title: string;
  children: ReactNode;
  close: () => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const id = useId();
  useEffect(() => {
    const dialog = ref.current!;
    dialog.showModal();
    const prev = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      dialog.close();
      document.body.style.overflow = prev;
    };
  }, []);
  return (
    <dialog
      ref={ref}
      aria-labelledby={id}
      onCancel={close}
      onClick={(e) => {
        if (e.target === ref.current) close();
      }}
    >
      <div className="dialog-body">
        <div className="dialog-title">
          <h2 id={id}>{title}</h2>
          <button className="icon" aria-label="Close dialog" onClick={close}>
            <X size={20} />
          </button>
        </div>
        {children}
      </div>
    </dialog>
  );
}

export function editing(target: EventTarget | null) {
  return (
    target instanceof HTMLElement &&
    (target.isContentEditable ||
      !!target.closest(
        "input,textarea,select,dialog,video,canvas,[role=slider]",
      ))
  );
}
export function InspectorNav({
  back,
  onBack,
  index,
  count,
  onMove,
  children,
}: {
  back: string;
  onBack: () => void;
  index: number;
  count: number;
  onMove: (change: number) => void;
  children?: ReactNode;
}) {
  const [copied, setCopied] = useState(false);
  const [manual, setManual] = useState(false);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (
        e.defaultPrevented ||
        e.altKey ||
        e.ctrlKey ||
        e.metaKey ||
        editing(e.target) ||
        document.fullscreenElement ||
        document.querySelector("dialog[open]")
      )
        return;
      if (e.key === "Escape") onBack();
      if (e.key === "ArrowLeft" && index > 0) onMove(-1);
      if (e.key === "ArrowRight" && index < count - 1) onMove(1);
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [index, count, onBack, onMove]);
  useEffect(() => {
    if (!copied) return;
    const t = setTimeout(() => setCopied(false), 2000);
    return () => clearTimeout(t);
  }, [copied]);
  return (
    <div className="inspect-nav">
      <button className="back" onClick={onBack}>
        <ArrowLeft size={17} />
        {back}
      </button>
      <div className="stepper">
        <button
          className="icon"
          onClick={() => onMove(-1)}
          disabled={index <= 0}
          aria-label="Previous item"
        >
          <ChevronLeft size={18} />
        </button>
        <span>
          {index + 1} / {count}
        </span>
        <button
          className="icon"
          onClick={() => onMove(1)}
          disabled={index >= count - 1}
          aria-label="Next item"
        >
          <ChevronRight size={18} />
        </button>
      </div>
      <div className="right">
        {children}
        <button
          className="btn copy"
          aria-label="Copy link"
          title="Copy link"
          onClick={async () => {
            try {
              await navigator.clipboard.writeText(location.href);
              setCopied(true);
            } catch {
              setManual(true);
            }
          }}
        >
          {copied ? <Check size={16} /> : <Copy size={16} />}
          <span>{copied ? "Copied" : "Copy link"}</span>
        </button>
      </div>
      {manual && (
        <Dialog title="Copy local link" close={() => setManual(false)}>
          <input
            autoFocus
            readOnly
            aria-label="Local link"
            value={location.href}
            onFocus={(e) => e.target.select()}
          />
        </Dialog>
      )}
    </div>
  );
}

export function CameraLink({ go }: { go: Nav }) {
  return (
    <a
      className="btn match-link"
      href="/?view=camera"
      onClick={(e) => {
        if (e.ctrlKey || e.metaKey || e.shiftKey) return;
        e.preventDefault();
        go({ view: "camera" }, { reset: true, top: true });
      }}
    >
      <Camera size={16} />
      Live camera
    </a>
  );
}
