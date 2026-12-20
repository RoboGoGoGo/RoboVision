import { useMemo, useState } from "react";
import {
  AlertTriangle,
  Box,
  Boxes,
  CheckCircle2,
  ChevronRight,
  Download,
  FlipHorizontal2,
  Image as Photo,
  Layers3,
  ScanLine,
  SquareDashed,
} from "lucide-react";
import {
  collisionLabel,
  pretty,
  type Scene,
  type SceneDetails,
  type SceneFrame,
  type SceneObject,
} from "../types";
import {
  Busy,
  Choice,
  DataError,
  Empty,
  InspectorNav,
  plural,
  CameraLink,
  QueryInput,
  Segments,
  useDetails,
  type PageProps,
} from "./shared";
import { dimensions, Specs } from "./scan";
import { Viewer } from "../viewer/viewer";
import type { Asset } from "../viewer/geometry";

function status(s: Scene) {
  if (s.room) return "Visual only";
  return s.ok == null ? "Unchecked" : s.ok ? "Passed" : "Issues";
}
function label(mode: string) {
  return mode === "Colmap"
    ? "COLMAP"
    : mode === "K anchor"
      ? "K + anchor"
      : mode;
}
function Badge({ s }: { s: Scene }) {
  return (
    <span
      className={"badge " + (s.ok === null ? "" : s.ok ? "ok" : "issue")}
      title={s.issues.join(", ")}
    >
      {s.ok === null ? (
        <i className="dot" />
      ) : s.ok ? (
        <CheckCircle2 size={14} />
      ) : (
        <AlertTriangle size={14} />
      )}
      {status(s)}
    </span>
  );
}
function Gallery({
  items,
  open,
}: {
  items: Scene[];
  open: (s: Scene) => void;
}) {
  const representative = items[0];
  return (
    <article className="scene-card panel">
      <button
        className={
          representative.kitchen?.projection
            ? "scene-image paired-thumb"
            : "scene-image"
        }
        aria-label={
          "Open " +
          representative.name +
          " · " +
          plural(representative.frames, "frame")
        }
        onClick={() => open(representative)}
      >
        {representative.kitchen?.projection ? (
          <>
            <img
              src={representative.thumb}
              alt="Source kitchen"
              loading="lazy"
            />
            <img
              src={representative.kitchen.projection}
              alt="Fitted kitchen"
              loading="lazy"
            />
          </>
        ) : representative.thumb ? (
          <img
            src={representative.thumb}
            alt="First recorded frame"
            loading="lazy"
          />
        ) : (
          <Boxes size={50} />
        )}
        <span>
          <Layers3 size={15} />
          {representative.kitchen?.projection
            ? "Source + render"
            : plural(representative.frames, "frame")}
        </span>
      </button>
      <div className="scene-card-body">
        <div className="section-line">
          <h2>{representative.name}</h2>
          <small>{representative.example ? "Sample" : "Local recording"}</small>
        </div>
        {items.map((s) => (
          <button className="scene-option" key={s.id} onClick={() => open(s)}>
            <Box size={16} />
            <b>
              {label(s.mode)}
              {s.kitchen?.seconds != null &&
                " · " + s.kitchen.seconds.toFixed(2) + " s"}
            </b>
            <span>
              {s.kitchen
                ? s.kitchen.placed + " / " + s.kitchen.detections + " placed"
                : s.room
                  ? s.room.triangles.toLocaleString() + " triangles"
                  : plural(s.objects, "object")}
            </span>
            <Badge s={s} />
            <ChevronRight size={17} />
          </button>
        ))}
      </div>
    </article>
  );
}
const identifier = (name: string) => name.replace(/^object_/, "");
const palette = [
  "#ff773e",
  "#19cf9f",
  "#609bff",
  "#ffd452",
  "#e888fd",
  "#5fd9ff",
];
function Detections({
  frame,
  objects,
  active,
  select,
}: {
  frame: SceneFrame;
  objects: { name: string }[];
  active?: string;
  select: (name: string) => void;
}) {
  const [size, setSize] = useState([640, 480]);
  const [overlay, setOverlay] = useState(true);
  const selected = active ? frame.objects[active] : undefined;
  return (
    <div className="recording-stage">
      <div
        className="recording-image"
        style={{
          width:
            "min(100%, calc(clamp(380px,36vw,630px) * " +
            size[0] / size[1] +
            "))",
        }}
      >
        <img
          src={frame.image}
          alt={"Frame " + frame.frame}
          onLoad={(e) =>
            setSize([
              e.currentTarget.naturalWidth,
              e.currentTarget.naturalHeight,
            ])
          }
        />
        {overlay && selected?.mask && (
          <div
            className="mask"
            style={{ maskImage: "url(" + selected.mask + ")" }}
          />
        )}
        {overlay &&
          objects.map((o, i) => {
            const hit = frame.objects[o.name];
            if (!hit || hit.box.length !== 4) return null;
            const [x, y, r, b] = hit.box;
            const color = palette[i % palette.length];
            return (
              <button
                key={o.name}
                aria-label={"Select " + o.name}
                title={pretty(hit.label)}
                onClick={() => select(o.name)}
                className="detection"
                data-dim={!!active && active !== o.name}
                style={{
                  left: (x * 100) / size[0] + "%",
                  top: (y * 100) / size[1] + "%",
                  width: ((r - x) * 100) / size[0] + "%",
                  height: ((b - y) * 100) / size[1] + "%",
                  borderColor: color,
                  zIndex: Math.ceil(
                    1000 * (1 - ((r - x) * (b - y)) / (size[0] * size[1])),
                  ),
                }}
              >
                <span style={{ background: color }}>{identifier(o.name)}</span>
              </button>
            );
          })}
      </div>
      <button
        className="btn overlay-button"
        title="Toggle object overlays"
        aria-pressed={overlay}
        onClick={() => setOverlay((v) => !v)}
      >
        <SquareDashed size={16} />
        Boxes
      </button>
    </div>
  );
}
function ObjectInfo({
  object: o,
  frame,
}: {
  object: SceneObject;
  frame?: SceneFrame;
}) {
  return (
    <section className="spec-block">
      <h2>
        {pretty(o.label || o.name)} · {identifier(o.name)}
      </h2>
      <Specs
        rows={[
          ["Geometry", o.geometry ? pretty(o.geometry) : null],
          ["RoboAssets design", o.design ? pretty(o.design) : null],
          ["Detection score", o.score?.toFixed(2)],
          ["Projected box IoU", o.projectionIoU?.toFixed(2)],
          ["Support", o.support ? pretty(o.support) : null],
          ["Review", o.warnings?.map(pretty).join(", ") || null],
          ["Role", pretty(o.role)],
          [
            "Predicted frame label",
            frame?.objects[o.name]?.label
              ? pretty(frame.objects[o.name].label)
              : null,
          ],
          ["Dimensions", o.size ? dimensions(o.size) : null],
          ["X, Y, Z (m)", o.position.map((n) => n.toFixed(3)).join(", ")],
          ["Yaw", ((o.yaw * 180) / Math.PI).toFixed(1) + "°"],
          ["Collision", collisionLabel(o.boxes)],
        ]}
      />
      {(o.model || o.native) && (
        <div className="object-links">
          {o.model && (
            <a href={o.model} download={o.name + ".glb"}>
              <Download size={14} />
              GLB
            </a>
          )}
          {o.native && (
            <a href={o.native} download={o.name + ".ggg"}>
              <Download size={14} />
              GGG
            </a>
          )}
        </div>
      )}
    </section>
  );
}
function Assembly({
  scene: s,
  d,
  ...props
}: PageProps & { scene: Scene; d: SceneDetails }) {
  const { query: q, go } = props;
  const [index, setIndex] = useState(0);
  const current = d.frames[index];
  const source = q.tab === "frames" && !!current;
  const [surfaceIndex, setSurfaceIndex] = useState(0);
  const [roomView, setRoomView] = useState<"all" | "background" | "objects">(
    "all",
  );
  const [lift, setLift] = useState(0);
  const surface = q.tab === "surface" ? s.surfaces?.[surfaceIndex] : undefined;
  const photoAsset = useMemo<Asset | undefined>(
    () =>
      surface
        ? {
            source: surface.camera,
            parts: [
              {
                name: "photo",
                model: surface.model,
                position: [0, 0, 0],
                yaw: 0,
                boxes: [],
              },
            ],
          }
        : undefined,
    [surface],
  );
  const compare =
    !!current && !!s.kitchen?.projection && (!q.tab || q.tab === "compare");
  const selected = d.objects.find((o) => o.name === q.object);
  const skipped = s.kitchen ? (d.skipped ?? []) : [];
  const pending = skipped.find((o) => o.name === q.object);
  const detections = [...d.objects, ...skipped];
  const versions = s.kitchen
    ? props.data.scenes.filter((v) => v.recording === s.recording && v.kitchen)
    : [];
  const select = (name: string) => {
    setLift(0);
    if (roomView === "background") setRoomView("all");
    go(
      {
        object: name === q.object ? null : name,
        ...(surface ? { tab: "scene" } : {}),
      },
      { replace: true },
    );
  };
  const asset = useMemo<Asset>(
    () => ({
      parts: s.room
        ? [
            {
              name: "room",
              model: s.room.model,
              position: [0, 0, 0],
              yaw: 0,
              boxes: [],
            },
          ]
        : s.layers
          ? [
              {
                name: "room_background",
                model: s.layers.background,
                backgroundTransform: s.layers.transform,
                position: [0, 0, 0],
                yaw: 0,
                boxes: [],
              },
              ...d.objects,
            ]
          : d.objects,
      source: d.camera,
      floor: !s.room && !s.layers,
      direction: [0.22, -1, 0.69],
    }),
    [d, s.room, s.layers],
  );
  const choose = (frame: number) => {
    setIndex(frame);
    go({ tab: "frames" }, { replace: true });
  };
  return (
    <>
      <div className="detail-heading">
        <div>
          <h1>{s.name}</h1>
          <div className="subtitle">
            {label(s.mode).toLowerCase() !== d.scale.toLowerCase() && (
              <>
                {label(s.mode)}
                <i />
              </>
            )}
            {pretty(d.scale)} scale
            <i />
            {s.kitchen ? (
              <>
                {s.kitchen.seconds != null && (
                  <>
                    {s.kitchen.seconds.toFixed(2)} s processing
                    <i />
                  </>
                )}
                {s.kitchen.detections} detections
                <i />
                {s.kitchen.placed} placed
                <i />
                {s.kitchen.catalog} catalog assets
              </>
            ) : s.room ? (
              plural(s.frames, "frame")
            ) : (
              plural(s.objects, "placed object")
            )}
            {s.example && (
              <>
                <i />
                Example preview
              </>
            )}
          </div>
        </div>
        {current && (
          <Segments
            label="Scene view"
            value={
              surface
                ? "surface"
                : compare
                  ? "compare"
                  : source
                    ? "frames"
                    : "scene"
            }
            options={
              [
                ...(s.kitchen?.projection
                  ? [["compare", "Compare"] as const]
                  : []),
                ...(s.surfaces?.length
                  ? [["surface", "Photo mesh"] as const]
                  : []),
                ["scene", "3D scene", <Boxes key="3" size={17} />],
                ["frames", "Source frames", <Photo key="s" size={16} />],
              ] as const
            }
            onChange={(tab) => go({ tab }, { replace: true })}
          />
        )}
      </div>
      <div className="detail-layout">
        <div className="main-column">
          {surface && photoAsset ? (
            <>
              <Viewer
                key={surface.model}
                asset={photoAsset}
                name={s.name + " photo mesh"}
              />
              <section className="evidence">
                <div className="section-line">
                  <h2>Visible surfaces · {surface.depth.toUpperCase()}</h2>
                  <a
                    className="btn"
                    href={surface.model}
                    download={s.name + ".glb"}
                  >
                    <Download size={14} /> GLB
                  </a>
                </div>
                <p>
                  {surface.triangles.toLocaleString()} triangles · Orbit
                  slightly to check depth. Hidden areas are missing. The mesh
                  contains the source photo and has no collision geometry.
                </p>
                {(s.surfaces?.length ?? 0) > 1 && (
                  <div className="kitchen-versions">
                    {s.surfaces?.map((v, i) => (
                      <button
                        key={i}
                        aria-pressed={i === surfaceIndex}
                        onClick={() => setSurfaceIndex(i)}
                      >
                        {i + 1} · {v.depth.toUpperCase()} ·{" "}
                        {v.triangles.toLocaleString()}
                      </button>
                    ))}
                  </div>
                )}
              </section>
            </>
          ) : compare ? (
            <section className="paired-source room-comparison">
              <figure>
                <figcaption>Source photo</figcaption>
                <div>
                  <img src={current.image} alt="Source kitchen" />
                  {q.object && current.objects[q.object]?.mask && (
                    <div
                      className="mask"
                      style={{
                        maskImage:
                          "url(" + current.objects[q.object].mask + ")",
                      }}
                    />
                  )}
                </div>
              </figure>
              <figure>
                <figcaption>3D render from estimated camera</figcaption>
                <button
                  onClick={() => go({ tab: "scene" }, { replace: true })}
                  title="Inspect the 3D scene"
                >
                  <img
                    src={s.kitchen?.projection}
                    alt="Reconstructed kitchen"
                  />
                </button>
              </figure>
            </section>
          ) : source ? (
            <Detections
              objects={detections}
              frame={current}
              select={select}
              active={q.object}
            />
          ) : s.room ? (
            <Viewer asset={asset} name={s.name} />
          ) : d.objects.length ? (
            <Viewer
              asset={asset}
              roomView={s.layers ? roomView : undefined}
              lift={s.layers ? lift / 100 : undefined}
              preview={s.example}
              name={s.name}
              selected={roomView === "background" ? undefined : selected?.name}
              pick={select}
            />
          ) : (
            <Empty title="No placed objects" />
          )}
          {current && !s.kitchen && (
            <section className="evidence">
              <div className="section-line">
                <h2>Recorded frames</h2>
                <small>
                  {!s.room && current.time.toFixed(2) + " s · "}Frame{" "}
                  {current.frame}
                </small>
              </div>
              <div className="frame-strip">
                {d.frames.map((f, i) => (
                  <button
                    key={i}
                    aria-pressed={index === i}
                    onClick={() => choose(i)}
                  >
                    <img
                      src={f.image}
                      loading="lazy"
                      alt={"Open frame " + f.frame}
                    />
                    <span>
                      {s.room ? "Frame " + f.frame : f.time.toFixed(1) + " s"}
                    </span>
                  </button>
                ))}
              </div>
              <p>
                {s.room
                  ? "Select a source image to compare with the reconstruction."
                  : "Select a frame to inspect the detected regions. Choose an object to see its mask when one is available."}
              </p>
            </section>
          )}
          {!!d.relations.length && (
            <section className="evidence">
              <div className="section-line">
                <h2>Spatial relationships</h2>
                <small>{plural(d.relations.length, "relation")}</small>
              </div>
              <div className="relations">
                {d.relations.map((r, i) => (
                  <span key={i}>
                    <FlipHorizontal2 size={15} />
                    {r.replaceAll("object_", "Object ")}
                  </span>
                ))}
              </div>
            </section>
          )}
        </div>
        {s.room ? (
          <aside className="inspector-panel scene-panel">
            <section className="spec-block">
              <div className="section-line">
                <h2>Room mesh</h2>
                <a
                  className="btn"
                  href={s.room.model}
                  download={s.name + ".glb"}
                >
                  <Download size={14} /> GLB
                </a>
              </div>
              <p>
                {s.room.triangles.toLocaleString()} triangles ·{" "}
                {(s.room.cell * 100).toFixed(2)} cm grid
              </p>
              <p>
                Orbit to inspect the surface. Unseen areas may have holes. This
                mesh has no collision geometry.
              </p>
              <p>
                The texture embeds {plural(s.room.views, "full source image")}.
                Check the images before sharing.
              </p>
            </section>
          </aside>
        ) : (
          <aside
            className={
              "inspector-panel scene-panel" +
              (s.kitchen ? " kitchen-panel" : "")
            }
          >
            {s.layers && (
              <section className="spec-block room-layers">
                <div className="section-line">
                  <h2>Room layers</h2>
                  <a
                    className="btn"
                    href={s.layers.model}
                    download={s.name + ".glb"}
                  >
                    <Download size={14} /> GLB
                  </a>
                </div>
                <Segments
                  label="Visible layers"
                  value={roomView}
                  options={[
                    ["all", "All"],
                    ["background", "Background"],
                    ["objects", "Objects"],
                  ]}
                  onChange={(v) => {
                    setRoomView(v);
                    if (source) go({ tab: "scene" }, { replace: true });
                  }}
                />
                {selected && roomView !== "background" && !source && (
                  <div className="room-lift">
                    <label htmlFor="room-lift">Preview lift · {lift} cm</label>
                    <input
                      id="room-lift"
                      aria-valuetext={lift + " cm"}
                      type="range"
                      min="0"
                      max="30"
                      value={lift}
                      onChange={(e) => setLift(Number(e.target.value))}
                    />
                    <button
                      className="btn"
                      disabled={!lift}
                      onClick={() => setLift(0)}
                    >
                      Reset pose
                    </button>
                  </div>
                )}
                <p>
                  {plural(s.frames, "shared frame")} · {s.layers.omitted}{" "}
                  omitted
                </p>
                <p>
                  Lift is visual only. Physics checks use the saved objects on a
                  flat plane. The background has no collisions.
                </p>
              </section>
            )}
            {versions.length > 1 && (
              <div className="kitchen-versions">
                {versions.map((v) => (
                  <button
                    key={v.id}
                    aria-pressed={v.id === s.id}
                    onClick={() =>
                      go({ scene: v.id, object: null }, { replace: true })
                    }
                  >
                    {label(v.mode)} · {v.kitchen?.placed} placed
                  </button>
                ))}
              </div>
            )}
            {d.review && (
              <details className="review-list" open>
                <summary>
                  Placement review ·{" "}
                  {d.review.edits.filter((r) => r.after != null).length} changed
                </summary>
                <p>
                  {d.review.noFit} without a fit · {d.review.edits.length}{" "}
                  reviewed
                </p>
                {d.review.edits.length > 0 && (
                  <div className="object-list">
                    {d.review.edits.map((r) => (
                      <button
                        key={r.name}
                        aria-pressed={q.object === r.name}
                        onClick={() => select(r.name)}
                      >
                        {pretty(r.label)} · {identifier(r.name)}
                        <small>
                          {pretty(r.status)}
                          {r.after != null && (
                            <>
                              {" "}
                              ·{" "}
                              {r.before != null && (
                                <>{r.before.toFixed(2)} → </>
                              )}
                              {r.after.toFixed(2)}
                            </>
                          )}
                        </small>
                      </button>
                    ))}
                  </div>
                )}
                <p>
                  Scores show projected mask overlap in the source photo. Select
                  a row to inspect the object.
                </p>
              </details>
            )}
            {s.kitchen && current && !source && !compare && (
              <section className="paired-source">
                <h2>Source photo</h2>
                <Detections
                  objects={detections}
                  frame={current}
                  active={q.object}
                  select={select}
                />
              </section>
            )}
            {selected ? (
              <ObjectInfo object={selected} frame={current} />
            ) : pending ? (
              <section className="spec-block">
                <h2>
                  {pretty(pending.label)} · {identifier(pending.name)}
                </h2>
                <p>{pretty(pending.reason)}</p>
                {pending.target && (
                  <button
                    className="btn"
                    onClick={() => select(pending.target)}
                  >
                    View object {identifier(pending.target)}
                  </button>
                )}
              </section>
            ) : (
              <div className="selection-tip">
                <ScanLine size={18} />
                Select an object to inspect its source, geometry and pose.
              </div>
            )}
            {skipped.length > 0 && (
              <details className="review-list">
                <summary>Unplaced detections · {skipped.length}</summary>
                <div className="object-list">
                  {skipped.map((o) => (
                    <button
                      key={o.name}
                      aria-pressed={q.object === o.name}
                      onClick={() => select(o.name)}
                    >
                      {pretty(o.label)} · {identifier(o.name)}
                      <small>{pretty(o.reason)}</small>
                    </button>
                  ))}
                </div>
              </details>
            )}
            <section className="validation">
              <div className="section-line">
                <h2>Layout checks</h2>
                <Badge s={s} />
              </div>
              {!!s.layers?.steps && <p>RoboPhysics · {s.layers.steps} steps</p>}
              {!!s.kitchen?.steps && (
                <p>RoboPhysics · {s.kitchen.steps} steps</p>
              )}
              {s.issues.length ? (
                s.issues.map((v, i) => (
                  <p className="scene-issue" key={i}>
                    {v.replaceAll("object_", "Object ")}
                  </p>
                ))
              ) : (
                <p>
                  {s.ok
                    ? "No placement issues were reported."
                    : "No validation report is available."}
                </p>
              )}
            </section>
            <section className="spec-block">
              <h2>
                {s.kitchen ? "Scene objects" : "Object labels"} ·{" "}
                {d.objects.length}
              </h2>
              <div className="object-list">
                {d.objects.map((o, i) => (
                  <button
                    key={o.name}
                    aria-pressed={selected?.name === o.name}
                    onClick={() => select(o.name)}
                  >
                    <i
                      className="dot"
                      style={{ background: palette[i % palette.length] }}
                    />
                    {pretty(o.label || o.name)}
                    <small>
                      {s.kitchen && o.geometry && pretty(o.geometry) + " · "}
                      {identifier(o.name)}
                    </small>
                    <ChevronRight size={15} />
                  </button>
                ))}
              </div>
            </section>
          </aside>
        )}
      </div>
    </>
  );
}
function SceneView(props: PageProps & { scene: Scene; items: Scene[] }) {
  const { scene: s, items, go } = props;
  const { data, error, retry } = useDetails<SceneDetails>(s.id, s.updated);
  const at = items.indexOf(s);
  return (
    <>
      <InspectorNav
        back="Scenes"
        onBack={() =>
          go({ scene: null, object: null, tab: null }, { top: true })
        }
        index={at}
        count={items.length}
        onMove={(delta) =>
          go(
            { scene: items[at + delta].id, object: null },
            { top: true, replace: true },
          )
        }
      >
        {s.json && (
          <a href={s.json} download="scene.json" className="btn primary">
            <Download size={16} />
            Scene JSON
          </a>
        )}
      </InspectorNav>
      {data ? (
        <Assembly key={s.id} {...props} d={data} />
      ) : error ? (
        <DataError retry={retry} />
      ) : (
        <Busy>Loading scene…</Busy>
      )}
    </>
  );
}
export function Scenes(props: PageProps) {
  const { data, query: q, go } = props;
  const term = (q.q ?? "").trim().toLowerCase();
  const groups = new Map<string, Scene[]>();
  const matches = data.scenes.filter(
    (s) =>
      (!q.filter || q.filter === status(s)) &&
      [s.name, label(s.mode), s.kitchen ? "kitchen" : "", ...s.issues]
        .join(" ")
        .toLowerCase()
        .includes(term),
  );
  // Prefer the fitted reconstruction within each source group.
  const recordings = new Map<string, number>();
  for (const s of matches) {
    if (s.kitchen)
      recordings.set(s.recording, (recordings.get(s.recording) ?? 0) + 1);
  }
  matches.sort(
    (a, b) =>
      (recordings.get(b.recording) ?? 0) - (recordings.get(a.recording) ?? 0) ||
      Number(b.mode === "Fitted") - Number(a.mode === "Fitted"),
  );
  for (const s of matches) {
    const key = s.recording;
    const group = groups.get(key) ?? [];
    group.push(s);
    groups.set(key, group);
  }
  if (q.scene) {
    const scene = data.scenes.find((s) => s.id === q.scene);
    return scene ? (
      <SceneView
        key={scene.id}
        {...props}
        scene={scene}
        items={matches.includes(scene) ? matches : data.scenes}
      />
    ) : (
      <Empty
        title="Scene unavailable"
        action="All scenes"
        onClick={() => go({ view: "scenes" }, { reset: true })}
      />
    );
  }
  return (
    <>
      <div className="title-row">
        <h1>Scenes</h1>
        <div className="search-actions">
          <QueryInput
            label="Search scenes, methods or issues…"
            value={q.q ?? ""}
            onChange={(q) => go({ q }, { replace: true })}
          />
          <CameraLink go={go} />
          <Choice
            value={q.filter ?? ""}
            label="Layout checks"
            className="select-outline"
            options={[
              ["", "All checks"],
              ["Passed", "Passed"],
              ["Issues", "Issues"],
              ["Unchecked", "Unchecked"],
            ]}
            onChange={(filter) => go({ filter })}
          />
        </div>
      </div>
      <div className="summary-line">
        <b>{plural(groups.size, "recording")}</b> ·{" "}
        {plural(matches.length, "reconstruction")} ·{" "}
        {matches.filter((s) => s.ok).length} passed layout checks
      </div>
      {groups.size ? (
        <div className="scene-grid">
          {Array.from(groups.entries()).map(([name, items]) => (
            <Gallery
              key={name}
              items={items}
              open={(s) => go({ scene: s.id }, { top: true })}
            />
          ))}
        </div>
      ) : (
        <Empty
          title="No matching scenes"
          action="Reset filters"
          onClick={() => go({ view: "scenes" }, { reset: true })}
        />
      )}
    </>
  );
}
