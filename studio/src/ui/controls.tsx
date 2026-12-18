import { useMemo, useState } from "react";
import {
  ArrowLeftRight,
  CheckCircle2,
  ChevronsRight,
  CircleDot,
  Download,
  RotateCcw,
  DoorOpen,
  Fingerprint,
  Gauge,
  Hand,
  History,
  Sigma,
} from "lucide-react";
import { hold, replay } from "../response";
import {
  percent,
  pretty,
  type Discovery,
  type DiscoveryDetails,
  type JointTrack,
  type Indicator,
} from "../types";
import {
  Busy,
  Choice,
  DataError,
  Empty,
  plural,
  useDetails,
  type PageProps,
} from "./shared";
import { ControlView } from "./control-view";
import { Motion, usePlayback } from "./control-motion";

function metric(c: JointTrack, q: number | null) {
  if (q === null) return "Missing";
  return c.unit === "rad"
    ? ((q * 180) / Math.PI).toFixed(1) + "°"
    : (q * 1000).toFixed(1) + " mm";
}
function label(c: JointTrack, tracks: JointTrack[]) {
  const base =
    (
      {
        push: "Button",
        slide: "Slide",
        dial: "Dial",
        tray: "Drawer",
        hinge: "Hinge",
      } as Record<string, string>
    )[c.kind] ?? pretty(c.kind);
  const same = tracks
    .filter((t) => t.kind === c.kind)
    .sort(
      (a, b) =>
        a.handle[0] - b.handle[0] ||
        b.handle[2] - a.handle[2] ||
        a.handle[1] - b.handle[1],
    );
  return same.length > 1 ? base + " " + (same.indexOf(c) + 1) : base;
}
const behavior = {
  level: "Momentary",
  toggle: "Toggle",
  proportional: "Proportional",
  set_reset: "Set / reset",
};
function Evidence({ d, item }: { d: DiscoveryDetails; item: Discovery }) {
  const files = [
    ["Native asset", "model.ggg", item.native],
    ["3D preview", "preview.glb", item.preview],
    ["Parts plan", "parts.json", item.plan],
    ["Report", "discovery.json", item.json],
  ];
  return (
    <section className="control-evidence">
      <div className="control-files">
        <h2>Evidence</h2>
        <div>
          {files.map(
            ([label, name, url]) =>
              url && (
                <a className="btn" download={name} href={url} key={name}>
                  <Download size={15} />
                  {label}
                </a>
              ),
          )}
        </div>
      </div>
      <p>
        {item.validation
          ? "Simulation reached both joint stops without a load. "
          : ""}
        {item.evidence === "logged_trials"
          ? "The recording includes logged actions and idle trials. "
          : item.outputs
            ? "These associations come from observation alone. "
            : ""}
        {item.outputs
          ? "Visible changes alone cannot establish how the real device works inside."
          : ""}
      </p>
      {d.controls.length > 0 && (
        <details>
          <summary>
            Geometry and motion · {plural(d.controls.length, "joint")}
          </summary>
          <div className="control-metrics">
            {d.controls.map((c) => (
              <article key={c.name}>
                <h3>
                  {label(c, d.controls)} <code>{c.name}</code>
                </h3>
                <dl>
                  <dt>Method</dt>
                  <dd>{pretty(c.estimator)}</dd>
                  <dt>Travel</dt>
                  <dd>{metric(c, c.travel)}</dd>
                  <dt>Axis</dt>
                  <dd>{c.axis.map((x) => Number(x.toFixed(3))).join(", ")}</dd>
                  {c.pivot && (
                    <>
                      <dt>Pivot (m)</dt>
                      <dd>
                        {c.pivot.map((x) => Number(x.toFixed(4))).join(", ")}
                      </dd>
                    </>
                  )}
                  <dt>Tracked</dt>
                  <dd>{percent(c.coverage, 1)}</dd>
                  <dt>Outline IoU</dt>
                  <dd>{percent(c.iou, 1)}</dd>
                  <dt>Residual</dt>
                  <dd>{(1000 * c.residual).toFixed(2)} mm</dd>
                  <dt>Stops</dt>
                  <dd>{c.stops ? "Both reached" : "Untested"}</dd>
                  {!!c.current.length && (
                    <>
                      <dt>Simulated current</dt>
                      <dd>
                        {c.current
                          .map((v) => (1000 * v).toFixed(1))
                          .join(" → ")}{" "}
                        mA
                      </dd>
                    </>
                  )}
                </dl>
              </article>
            ))}
          </div>
        </details>
      )}
      {d.outputs.length > 0 && (
        <details>
          <summary>
            Response tests · {d.split} fit frames · {item.frames - d.split!}{" "}
            held out
          </summary>
          <p>
            Balanced mean absolute error gives active and inactive frames equal
            weight. A lower error means the predicted brightness matched the
            recording more closely.
          </p>
          <div className="control-metrics">
            {d.outputs.map((o) => (
              <article key={o.name}>
                <h3>
                  {behavior[o.kind]} <code>{o.name}</code>
                </h3>
                <dl>
                  <dt>Inputs</dt>
                  <dd>{o.inputs.join(", ")}</dd>
                  {o.kind === "proportional" ? (
                    <>
                      <dt>Exponent</dt>
                      <dd>{o.exponent}</dd>
                    </>
                  ) : (
                    <>
                      <dt>Off / on</dt>
                      <dd>
                        {percent(o.low)} / {percent(o.high)}
                      </dd>
                    </>
                  )}
                  <dt>Delay</dt>
                  <dd>{plural(o.lag, "frame")}</dd>
                  <dt>Fit error</dt>
                  <dd>{percent(o.fit, 2)}</dd>
                  <dt>Held-out error</dt>
                  <dd>{percent(o.check, 2)}</dd>
                  {o.inputs.map(
                    (k) =>
                      d.trialCounts[k]?.length > 0 && (
                        <div className="control-counts" key={k}>
                          <dt>{k} trials</dt>
                          <dd>{d.trialCounts[k].join(" / ")}</dd>
                        </div>
                      ),
                  )}
                  {d.idle.length > 0 && (
                    <>
                      <dt>Idle trials</dt>
                      <dd>{d.idle.join(" / ")}</dd>
                    </>
                  )}
                </dl>
              </article>
            ))}
          </div>
        </details>
      )}
      {d.rejected.length > 0 && (
        <details open={!d.controls.length}>
          <summary>Rejected candidates · {d.rejected.length}</summary>
          <ul>
            {d.rejected.map((row, i) => (
              <li key={i}>
                {pretty(row.reason)}
                {row.cells > 0 && " · " + row.cells + " cells"}
              </li>
            ))}
          </ul>
        </details>
      )}
    </section>
  );
}
function Experiment({ d, item }: { d: DiscoveryDetails; item: Discovery }) {
  const [manual, setManual] = useState(false);
  const [control, setControl] = useState(d.controls[0]);
  const [output, setOutput] = useState<Indicator | undefined>(
    d.outputs.find((o) => o.inputs.includes(control.name)) ?? d.outputs[0],
  );
  const [device, update] = useState(() => hold(d));
  const model = useMemo(() => replay(d), [d]);
  const player = usePlayback(d);
  const { frame } = player;
  const positions: Record<string, number | null> = manual
    ? device.positions
    : Object.fromEntries(d.controls.map((c) => [c.name, c.positions[frame]]));
  const outputs = manual ? device.outputs : model[frame];
  const names = Object.fromEntries(
    d.controls.map((c) => [c.name, label(c, d.controls)]),
  );
  const q = positions[control.name];
  function select(k: string) {
    const track = d.controls.find((c) => c.name === k);
    if (!track) return;
    setControl(track);
    if (!output?.inputs.includes(k))
      setOutput(d.outputs.find((o) => o.inputs.includes(k)));
  }
  function choose(o: Indicator) {
    setOutput(o);
    if (!o.inputs.includes(control.name))
      setControl(d.controls.find((c) => c.name === o.inputs[0])!);
  }
  function move(key: string, value: number) {
    update((prev) => hold(d, prev, { [key]: value }));
  }
  function press(key: string) {
    const c = d.controls.find((c) => c.name === key)!;
    move(key, (positions[key] ?? 0) > c.travel / 2 ? 0 : c.travel);
  }
  function changeMode(live: boolean) {
    player.play(false);
    setManual(live);
  }
  const display = (o: Indicator, value: number) =>
    o.kind === "proportional" ? percent(value) : value >= 0.5 ? "On" : "Off";
  return (
    <>
      <div className="control-strip" data-manual={manual}>
        <div className="control-switch">
          <button onClick={() => changeMode(false)} aria-pressed={!manual}>
            <History size={16} />
            Replay
          </button>
          <button onClick={() => changeMode(true)} aria-pressed={manual}>
            <Hand size={16} />
            Try controls
          </button>
        </div>
        <span>
          {manual
            ? "Rule preview · no physics"
            : plural(item.frames, "frame") +
              " · " +
              plural(d.events.length, "transition")}
        </span>
        {item.validation && (
          <span className="control-pass">
            <CheckCircle2 size={16} />
            Stops verified
          </span>
        )}
      </div>
      <div className="control-grid">
        <div className="control-frame">
          <ControlView
            item={item}
            d={d}
            positions={positions}
            outputs={outputs}
            selected={control.name}
            pick={(key) => {
              select(key);
              if (manual) press(key);
            }}
          />
          {manual ? (
            <div className="control-manual">
              <div>
                <h2>{names[control.name]}</h2>
                <span>{metric(control, q)}</span>
                <button className="btn" onClick={() => update(hold(d))}>
                  <RotateCcw size={14} />
                  Reset all
                </button>
              </div>
              <label>
                <span>{metric(control, 0)}</span>
                <input
                  type="range"
                  aria-label={names[control.name] + " position"}
                  aria-valuetext={metric(control, q)}
                  min={0}
                  max={1000}
                  value={Math.round(((q ?? 0) / control.travel) * 1000)}
                  onChange={(e) =>
                    move(
                      control.name,
                      (e.target.valueAsNumber * control.travel) / 1000,
                    )
                  }
                />
                <span>{metric(control, control.travel)}</span>
              </label>
              <p>
                Click a part to move it between stops, or adjust its position
                here. Each pose is held until the indicators settle.
              </p>
            </div>
          ) : (
            <Motion
              d={d}
              player={player}
              control={control}
              output={output}
              model={model}
            />
          )}
        </div>
        <div className="control-side">
          <section>
            <h2>
              Moving parts <span>{d.controls.length}</span>
            </h2>
            {d.rgb?.kind === "rotary" && d.rgb.capDepth !== null && (
              <p>
                RGB only · {(d.rgb.capDepth * 1000).toFixed(1)} mm cap thickness{" "}
                {d.rgb.supplied ? "supplied" : "assumed from radius"}
              </p>
            )}
            {d.rgb?.kind === "opening" && (
              <p>
                Calibrated RGB · {plural(d.rgb.poses, "distinct pose")} ·{" "}
                {d.rgb.automatic ? "automatic" : "tracked"} grip
              </p>
            )}
            <div className="control-list">
              {[...d.controls]
                .sort(
                  (a, b) =>
                    a.handle[0] - b.handle[0] || b.handle[2] - a.handle[2],
                )
                .map((c) => {
                  const Icon =
                    c.kind === "dial"
                      ? Gauge
                      : c.kind === "push"
                        ? Fingerprint
                        : c.kind === "hinge"
                          ? DoorOpen
                          : ArrowLeftRight;
                  const pos = positions[c.name];
                  const activated = (pos ?? 0) > c.travel / 2;
                  const verb =
                    c.kind === "push"
                      ? activated
                        ? "Release"
                        : "Press"
                      : c.kind === "dial"
                        ? activated
                          ? "Return"
                          : "Turn"
                        : activated
                          ? "Close"
                          : "Open";
                  return (
                    <div
                      key={c.name}
                      className="control-row"
                      data-active={control === c}
                    >
                      <button
                        className="control-part"
                        aria-pressed={control === c}
                        title={"Select " + names[c.name]}
                        onClick={() => select(c.name)}
                      >
                        <Icon size={19} />
                        <span>
                          {names[c.name]}
                          <i>
                            <i
                              style={{ width: percent((pos ?? 0) / c.travel) }}
                            />
                          </i>
                        </span>
                        <b>{metric(c, pos)}</b>
                      </button>
                      {manual && (
                        <button
                          className="control-press"
                          aria-label={verb + " " + names[c.name]}
                          onClick={() => {
                            select(c.name);
                            press(c.name);
                          }}
                        >
                          {verb}
                        </button>
                      )}
                    </div>
                  );
                })}
            </div>
          </section>
          <section>
            <h2>
              Indicators <span>{d.outputs.length}</span>
            </h2>
            {!d.outputs.length && (
              <p>
                {d.responses === "single_stroke"
                  ? "One opening measures motion. Repeat the action to test for a visible response."
                  : d.responses === "no_rgb"
                    ? "RGB frames are needed to detect a visible response."
                    : d.responses === "need_repetitions"
                      ? "Record repeated activations followed by idle periods to test responses."
                      : "No repeatable indicator rule met the checks."}
              </p>
            )}
            <div className="control-list">
              {d.outputs.map((o) => {
                const level = outputs[o.name];
                return (
                  <button
                    key={o.name}
                    onClick={() => choose(o)}
                    className="control-response"
                    aria-pressed={o === output}
                  >
                    <i
                      style={{
                        backgroundColor: "rgb(" + o.active.join(",") + ")",
                      }}
                    />
                    <span>
                      {behavior[o.kind]}
                      <small>{o.inputs.map((i) => names[i]).join(" / ")}</small>
                    </span>
                    <b data-on={level > 0.02}>{display(o, level)}</b>
                  </button>
                );
              })}
            </div>
          </section>
          {output && (
            <div className="control-compare">
              {manual ? (
                <div>
                  <CircleDot size={16} />
                  <span>Settled value</span>
                  <strong>{display(output, outputs[output.name])}</strong>
                </div>
              ) : (
                <div>
                  <ChevronsRight size={16} />
                  <span>Observed / predicted</span>
                  <strong>
                    {display(output, output.levels[frame])} /{" "}
                    {display(output, outputs[output.name])}
                  </strong>
                </div>
              )}
              <div>
                <Sigma size={16} />
                <span>Held-out error</span>
                <strong>{percent(output.check, 2)}</strong>
              </div>
            </div>
          )}
        </div>
      </div>
      <Evidence d={d} item={item} />
    </>
  );
}
function Inspection({ item }: { item: Discovery }) {
  const { data, error, retry } = useDetails<DiscoveryDetails>(
    item.id,
    item.updated,
  );
  if (error) return <DataError retry={retry} />;
  if (!data) return <Busy>Reading motion…</Busy>;
  if (!data.controls.length)
    return (
      <>
        <Empty
          title="No controls recovered"
          caption="The recording did not establish an independent moving part. Check visibility, camera alignment and repeated motion."
        />
        <Evidence item={item} d={data} />
      </>
    );
  return <Experiment d={data} item={item} />;
}

export function Controls({ data, go, query }: PageProps) {
  const items = data.discoveries;
  const item = query.control
    ? items.find((row) => row.id === query.control)
    : items[0];
  return (
    <div className="control-page">
      <div className="title-row">
        <div>
          <h1>Controls</h1>
          {item?.example && (
            <span className="control-demo">Synthetic example</span>
          )}
        </div>
        {item &&
          (items.length > 1 ? (
            <Choice
              className="select-outline"
              label="Discovery"
              value={item.id}
              options={items.map((v) => [
                v.id,
                pretty(v.name) +
                  " · " +
                  v.folder +
                  " · " +
                  v.frames +
                  " frames",
              ])}
              onChange={(control) => go({ control })}
            />
          ) : (
            <span className="control-name">
              {pretty(item.name)} · {item.face.toUpperCase()} face
            </span>
          ))}
      </div>
      {item ? (
        <Inspection key={item.id + "-" + item.updated} item={item} />
      ) : query.control ? (
        <Empty
          title="Recording unavailable"
          action="Show available recordings"
          onClick={() => go({ control: null })}
        />
      ) : (
        <Empty
          title="No discoveries yet"
          caption="Save a discovery under a monitored run folder to inspect the recovered parts here."
        />
      )}
    </div>
  );
}
