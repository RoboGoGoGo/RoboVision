import { useMemo, useState, type ReactNode } from "react";
import {
  ArrowRight,
  Bone,
  Box,
  Boxes,
  Camera,
  ChevronDown,
  CircleDot,
  Dumbbell,
  Hammer,
  Home,
  LayoutGrid,
  List,
  ListFilter,
  MonitorSmartphone,
  Package,
  ShoppingBasket,
  SlidersHorizontal,
  Utensils,
  X,
} from "lucide-react";
import {
  featured,
  grades,
  labelStatus,
  librarySelection,
  type LabelSource,
  pretty,
  quality,
  type Run,
  type Scan,
} from "../types";
import {
  BookmarkButton,
  Choice,
  Dialog,
  Empty,
  href,
  plural,
  CameraLink,
  QueryInput,
  Score,
  Segments,
  type PageProps,
  type Params,
} from "./shared";
import { Thumb } from "./thumb";
import { ScanInspector } from "./scan";

const groups = {
  "Tools & hardware": Hammer,
  "Kitchen & dining": Utensils,
  "Home & office": Home,
  Electronics: MonitorSmartphone,
  "Food & grocery": ShoppingBasket,
  "Sports & play": Dumbbell,
  "Personal items": Bone,
  Other: Package,
};
const sorts: [string, string][] = [
  ["featured", "Featured"],
  ["name", "Name A–Z"],
  ["low", "Lowest IoU"],
  ["high", "Highest IoU"],
  ["recent", "Newest first"],
  ["faces", "Most triangles"],
];
const sortFn: Record<string, (a: Scan, b: Scan) => number> = {
  featured: (a, b) => featured(a.key) - featured(b.key),
  name: (a, b) => a.name.localeCompare(b.name),
  high: (a, b) => (b.median ?? -1) - (a.median ?? -1),
  low: (a, b) => (a.median ?? 2) - (b.median ?? 2),
  recent: (a, b) => b.updated - a.updated,
  faces: (a, b) => b.faces - a.faces,
};
const filterKeys = ["category", "grade", "label", "views", "local"];
const reset = {
  label: "",
  category: "",
  grade: "",
  views: "",
  local: "",
  q: "",
};
function list(scans: Scan[], q: Params) {
  const parts = (q.q ?? "").toLowerCase().trim().split(/\s+/).filter(Boolean);
  return scans.filter(
    (s) =>
      (!q.category || s.category === q.category) &&
      (!q.grade || quality(s.median) === q.grade) &&
      (!q.label || s.labelSource === q.label) &&
      (!q.views || s.views >= Number(q.views)) &&
      (!q.local || !s.preview) &&
      parts.every((p) =>
        [
          s.name,
          s.key,
          s.sequence ?? "",
          s.category,
          s.source,
          ...(s.suggestions ?? []),
          ...(s.suggestions ?? []).map(pretty),
        ]
          .join(" ")
          .toLowerCase()
          .includes(p),
      ),
  );
}
function Filters({
  initial,
  close,
  scans,
  apply,
}: {
  initial: Params;
  close: () => void;
  scans: Scan[];
  apply: (v: Params) => void;
}) {
  const [draft, set] = useState(initial);
  const change = (key: string, value: string) =>
    set((prev) => ({ ...prev, [key]: value }));
  const count = list(scans, draft).length;
  return (
    <Dialog title="Filter scans" close={close}>
      <div className="form">
        <label>
          Category
          <select
            value={draft.category ?? ""}
            onChange={(e) => change("category", e.target.value)}
          >
            <option value="">All categories</option>
            {Object.keys(groups)
              .filter((k) => scans.some((s) => s.category === k))
              .map((k) => (
                <option key={k}>{k}</option>
              ))}
          </select>
        </label>
        <label>
          Silhouette quality
          <select
            value={draft.grade ?? ""}
            onChange={(e) => change("grade", e.target.value)}
          >
            <option value="">All scores</option>
            <option value="Strong">Strong · at least 75%</option>
            <option value="Fair">Fair · 50% to under 75%</option>
            <option value="Needs review">Needs review · below 50%</option>
            <option value="Unscored">Unscored</option>
          </select>
        </label>
        {scans.some((s) => s.labelSource) && (
          <label>
            Object name
            <select
              value={draft.label ?? ""}
              onChange={(e) => change("label", e.target.value)}
            >
              <option value="">All names</option>
              {Object.entries(labelStatus)
                .filter(([k]) => scans.some((s) => s.labelSource === k))
                .map(([k, v]) => (
                  <option key={k} value={k}>
                    {v}
                  </option>
                ))}
            </select>
          </label>
        )}
        <label>
          Minimum input views
          <select
            value={draft.views ?? ""}
            onChange={(e) => change("views", e.target.value)}
          >
            <option value="">Any number</option>
            {[2, 4, 8, 12, 16].map((n) => (
              <option key={n} value={n}>
                {n} or more
              </option>
            ))}
          </select>
        </label>
        <label className="checkbox">
          <input
            type="checkbox"
            checked={!!draft.local}
            onChange={(e) => change("local", e.target.checked ? "1" : "")}
          />
          Only full local exports
        </label>
      </div>
      <div className="dialog-actions">
        <button
          className="quiet"
          onClick={() => set({ ...draft, ...reset, q: draft.q ?? "" })}
        >
          Reset filters
        </button>
        <button
          className="btn primary"
          onClick={() =>
            apply(
              Object.fromEntries(filterKeys.map((k) => [k, draft[k] ?? ""])),
            )
          }
        >
          Show {plural(count, "scan")}
        </button>
      </div>
    </Dialog>
  );
}
function FilterRow({
  selected,
  children,
  count,
  onClick,
}: {
  selected: boolean;
  children: ReactNode;
  count: number;
  onClick: () => void;
}) {
  return (
    <button className="filter-row" aria-pressed={selected} onClick={onClick}>
      {children}
      <span>{count.toLocaleString("en-US")}</span>
    </button>
  );
}

const hasPair = (s: Scan) => !!(s.input && s.original && s.thumb);

function cardCaption(s: Scan, paired: boolean, run?: Run) {
  const views = plural(s.views, "view");
  if (s.product) {
    const fields = [views];
    if (paired || !s.episodeCount) fields.unshift(s.product);
    if (s.episodeCount) fields.push(plural(s.episodeCount, "episode"));
    return fields.join(" · ");
  }
  if (s.labelSource) return labelStatus[s.labelSource] + " · " + views;
  return run?.name ?? views + " · " + s.faces.toLocaleString("en-US") + " tris";
}

function Card({
  scan: s,
  preview,
  rows,
  query,
  go,
  saved,
  save,
  run,
}: {
  scan: Scan;
  preview: "pair" | "source" | "model";
  rows: boolean;
  run?: Run;
} & Pick<PageProps, "query" | "go" | "saved" | "save">) {
  const paired = preview === "pair" && hasPair(s);
  const compare = { scan: s.id, tab: "compare" };
  return (
    <article className="scan-card">
      {paired && (
        <a
          className="asset-view asset-source"
          href={href(query, compare)}
          aria-label={"Compare source and model for " + s.name}
          title="Compare at the same camera angle"
          onClick={(e) => {
            if (e.ctrlKey || e.metaKey || e.shiftKey) return;
            e.preventDefault();
            go(compare, { top: true });
          }}
        >
          <Thumb scan={s} source />
          <span>Source crop</span>
        </a>
      )}
      <a
        title={"Inspect " + s.name}
        href={href(query, { scan: s.id })}
        onClick={(e) => {
          if (e.ctrlKey || e.metaKey || e.shiftKey) return;
          e.preventDefault();
          go({ scan: s.id }, { top: true });
        }}
      >
        {paired ? (
          <div className="asset-view asset-model">
            <ArrowRight size={26} aria-hidden="true" />
            <Thumb scan={s} overview />
            <span>3D asset</span>
          </div>
        ) : (
          <div className="thumb">
            <Thumb scan={s} source={preview === "source"} overview />
          </div>
        )}
        <div className="scan-info">
          <div className="scan-label">
            <h2 title={s.name}>{s.name}</h2>
            <small>{cardCaption(s, paired, run)}</small>
          </div>
          {rows && (
            <>
              <span className="row-cat">{s.category}</span>
              <span className="row-source">{pretty(s.source)} scale</span>
            </>
          )}
          {(!s.product || s.median !== null) && <Score value={s.median} />}
        </div>
      </a>
      <BookmarkButton id={s.id} name={s.name} saved={saved} save={save} />
    </article>
  );
}

export function Library(props: PageProps) {
  const { data, query: q, go, saved } = props;
  const [filter, setFilter] = useState(false);
  const onlySaved = q.saved === "1";
  const {
    groups: collections,
    group,
    selected: run,
    scans: scope,
  } = useMemo(
    () => librarySelection(data, q.run, onlySaved),
    [data, q.run, onlySaved],
  );
  const products = !!group && !onlySaved;
  const scans = useMemo(
    () => (onlySaved ? scope.filter((s) => saved.includes(s.id)) : scope),
    [scope, onlySaved, saved],
  );
  const sort = Object.hasOwn(sortFn, q.sort) ? q.sort : "featured";
  const items = useMemo(
    () =>
      list(scans, q).sort((a, b) => {
        if (group && sort === "featured") {
          if (
            group.id === "products" &&
            a.productOrder !== undefined &&
            b.productOrder !== undefined
          )
            return a.productOrder - b.productOrder;
          return b.updated - a.updated;
        }
        return sortFn[sort](a, b) || a.name.localeCompare(b.name);
      }),
    [scans, q, sort, group],
  );
  const count = filterKeys.filter((k) => !!q[k]).length;
  const catFilter = list(scans, { ...q, category: "" });
  const gradeFilter = list(scans, { ...q, grade: "" });
  const rows = q.layout === "list";
  const pairs = products && !rows && scans.some(hasPair);
  const defaultPreview = pairs ? "pair" : "model";
  const preview =
    q.show === "source" || q.show === "model" ? q.show : defaultPreview;
  if (q.scan) {
    const scan = data.scans.find((s) => s.id === q.scan);
    if (!scan)
      return (
        <Empty
          title="Scan unavailable"
          caption="The selected result is no longer in the local index."
          action="Return to library"
          onClick={() => go({}, { reset: true })}
        />
      );
    const neighbors = items.some((s) => s.id === scan.id)
      ? items
      : data.scans.filter((s) => s.run === scan.run);
    return (
      <ScanInspector
        key={scan.id}
        {...props}
        scan={scan}
        neighbors={neighbors}
      />
    );
  }
  const runOptions: [string, string][] = (
    products ? collections : [...collections, ...data.runs]
  ).map((r) => [r.id, r.name]);
  if (onlySaved) runOptions.unshift(["", "All runs"]);
  const filtersPresent = !!q.q || count > 0;
  const toggle = (field: string, value: string) =>
    go({ [field]: q[field] === value ? null : value });
  const present = Object.keys(groups).filter((k) =>
    scans.some((s) => s.category === k),
  );
  return (
    <>
      <div className="title-row">
        <h1>
          {onlySaved
            ? "Saved scans"
            : products
              ? "Asset library"
              : "Scan library"}
        </h1>
        <div className="search-actions">
          <QueryInput
            value={q.q ?? ""}
            label={
              products
                ? "Search assets…"
                : "Search scans, categories or sequence IDs…"
            }
            onChange={(q) => go({ q }, { replace: true })}
          />
          <CameraLink go={go} />
          {data.scenes.some((s) => s.kitchen) && (
            <a
              className="btn match-link"
              href="/?view=scenes&q=kitchen"
              onClick={(e) => {
                if (e.ctrlKey || e.metaKey || e.shiftKey) return;
                e.preventDefault();
                go(
                  { view: "scenes", q: "kitchen" },
                  { reset: true, top: true },
                );
              }}
            >
              <Boxes size={16} />
              Kitchens
            </a>
          )}
          {products && !!data.matches?.length && (
            <a
              className="btn match-link"
              href="/?view=matches"
              onClick={(e) => {
                if (e.ctrlKey || e.metaKey || e.shiftKey) return;
                e.preventDefault();
                go({ view: "matches" }, { reset: true, top: true });
              }}
            >
              Review {data.matches[0].pairs.length} matches{" "}
              <ArrowRight size={16} />
            </a>
          )}
          {!products && (
            <button
              className={"btn filter-btn" + (count ? " selected" : "")}
              onClick={() => setFilter(true)}
            >
              <SlidersHorizontal size={17} />
              Filters{count > 0 && <b>{count}</b>}
            </button>
          )}
        </div>
      </div>
      <div className={products ? "asset-library" : "catalog-layout"}>
        {!products && (
          <aside className="sidebar">
            {!!collections.length && (
              <section>
                <h2>Products</h2>
                {collections.map((item) => (
                  <FilterRow
                    key={item.id}
                    count={item.scans.length}
                    selected={group?.id === item.id}
                    onClick={() =>
                      go({ ...reset, run: item.id }, { top: true })
                    }
                  >
                    <Box size={16} />
                    {item.name}
                  </FilterRow>
                ))}
              </section>
            )}
            <section>
              <h2>Categories</h2>
              <FilterRow
                count={catFilter.length}
                selected={!q.category}
                onClick={() => go({ category: null })}
              >
                <Boxes size={17} />
                All scans
              </FilterRow>
              {present.map((k) => {
                const Icon = groups[k as keyof typeof groups];
                return (
                  <FilterRow
                    key={k}
                    count={catFilter.filter((s) => s.category === k).length}
                    selected={q.category === k}
                    onClick={() => toggle("category", k)}
                  >
                    <Icon size={17} />
                    {k}
                  </FilterRow>
                );
              })}
            </section>
            <section>
              <h2>Quality</h2>
              {grades
                .filter((g) => scans.some((s) => quality(s.median) === g))
                .map((g) => (
                  <FilterRow
                    key={g}
                    count={
                      gradeFilter.filter((s) => quality(s.median) === g).length
                    }
                    selected={q.grade === g}
                    onClick={() => toggle("grade", g)}
                  >
                    <span className="grade-dot" data-grade={g}>
                      <i className="dot" />
                    </span>
                    {g}
                  </FilterRow>
                ))}
              <details className="explain">
                <summary>
                  How are scans scored?
                  <ChevronDown size={13} />
                </summary>
                <p>
                  Each score is the median silhouette overlap (IoU) on held-out
                  frames. Strong starts at 75%. Fair starts at 50%. Lower scores
                  need review. Scale and physical accuracy need separate checks.
                </p>
              </details>
            </section>
            <section>
              <h2>Reconstruction runs</h2>
              {data.runs.map((r) => (
                <FilterRow
                  key={r.id}
                  count={r.completed}
                  selected={run?.id === r.id}
                  onClick={() => go({ ...reset, run: r.id }, { top: true })}
                >
                  <CircleDot size={16} />
                  {r.name}
                </FilterRow>
              ))}
            </section>
          </aside>
        )}
        <section aria-label={products ? "Assets" : "Scans"}>
          <div className="library-toolbar">
            <div className="result-count" role="status">
              <strong>
                {plural(items.length, products ? "asset" : "scan")}
              </strong>
              {runOptions.length > 1 ? (
                <>
                  <span>from</span>
                  <Choice
                    className="run-choice"
                    value={group?.id ?? run?.id ?? ""}
                    label={products ? "Asset collection" : "Reconstruction run"}
                    options={runOptions}
                    onChange={(run) =>
                      go({ ...reset, run, sort: null, layout: null })
                    }
                  />
                </>
              ) : run?.example ? (
                <span>· Example previews</span>
              ) : null}
            </div>
            <div className="display-options">
              {scans.some((s) => s.original) && (
                <Segments
                  label="Preview images"
                  value={preview}
                  options={
                    [
                      ...(pairs ? [["pair", "Pairs"] as const] : []),
                      [
                        "model",
                        products ? "3D models" : "3D scans",
                        <Box size={15} key="box" />,
                      ],
                      ["source", "Source", <Camera size={15} key="source" />],
                    ] as const
                  }
                  onChange={(show) =>
                    go(
                      { show: show === defaultPreview ? null : show },
                      { replace: true },
                    )
                  }
                />
              )}
              {(!products || sort !== "featured") && (
                <Choice
                  value={sort}
                  label="Sort scans"
                  options={sorts}
                  icon={<ListFilter size={17} />}
                  onChange={(sort) =>
                    go({ sort: sort === "featured" ? null : sort })
                  }
                />
              )}
              {(!products || rows) && (
                <Segments
                  compact
                  label="Layout"
                  value={rows ? "list" : "grid"}
                  options={
                    [
                      ["grid", "Grid view", <LayoutGrid size={16} key="g" />],
                      ["list", "List view", <List size={18} key="l" />],
                    ] as const
                  }
                  onChange={(layout) =>
                    go(
                      { layout: layout === "grid" ? null : layout },
                      { replace: true },
                    )
                  }
                />
              )}
            </div>
          </div>
          {count > 0 && (
            <div className="chips">
              {filterKeys
                .filter((k) => q[k])
                .map((k) => (
                  <button key={k} onClick={() => go({ [k]: null })}>
                    {k === "label"
                      ? (labelStatus[q[k] as LabelSource] ?? q[k])
                      : k === "local"
                        ? "Full exports"
                        : k === "views"
                          ? q[k] + "+ views"
                          : q[k]}
                    <X size={14} />
                  </button>
                ))}
              <button className="quiet" onClick={() => go({ ...reset })}>
                Clear all
              </button>
            </div>
          )}
          {items.length ? (
            <div
              className={rows ? "scan-list" : "scan-grid"}
              data-paired={preview === "pair"}
            >
              {items.map((s) => (
                <Card
                  key={s.id}
                  {...props}
                  rows={rows}
                  scan={s}
                  preview={preview}
                  run={
                    onlySaved
                      ? data.runs.find((r) => r.id === s.run)
                      : undefined
                  }
                />
              ))}
            </div>
          ) : filtersPresent ? (
            <Empty
              title={products ? "No matching assets" : "No matching scans"}
              caption={
                products
                  ? "Try another name or clear your search."
                  : "Try a different category, score or search term."
              }
              action="Clear all filters"
              onClick={() => go(reset)}
            />
          ) : onlySaved ? (
            <Empty
              title="No saved scans"
              caption="Use the bookmark on a scan to keep it here."
              action="Explore scans"
              onClick={() => go({}, { reset: true })}
            />
          ) : (
            <Empty
              title="No scans yet"
              caption="Completed scans appear here when the local export is ready."
              action="Monitor runs"
              onClick={() => go({ view: "runs" }, { reset: true })}
            />
          )}
        </section>
      </div>
      {filter && (
        <Filters
          initial={q}
          scans={scans}
          close={() => setFilter(false)}
          apply={(v) => {
            go(v);
            setFilter(false);
          }}
        />
      )}
    </>
  );
}
