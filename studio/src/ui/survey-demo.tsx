import { useId } from "react";
import example from "../../../examples/survey.json";

export const demo = example;

// Draw the reference scene independently of the editable observations.
export function SurveyDemo({ frame }: { frame: number }) {
  const id = useId();
  const [x, y, z] = [
    [-0.065, -0.49, 0.81],
    [0.3, -0.66, 0.72],
    [0.68, -0.51, 0.85],
  ][frame];
  const dx = 0.3 - x,
    dy = 0.2 - y,
    dz = 0.05 - z;
  const flat = Math.hypot(dx, dy),
    norm = Math.hypot(flat, dz);
  function project(a: number, b: number, c: number) {
    const u = a - x,
      v = b - y,
      w = c - z;
    const k = (900 * norm) / (u * dx + v * dy + w * dz);
    return [
      480 + (k * (u * dy - v * dx)) / flat,
      320 + (k * (((u * dx + v * dy) * dz) / flat - w * flat)) / norm,
    ].join(",");
  }
  const rect = (a: number, b: number, c: number, d: number, h: number) =>
    [
      project(a, b, h),
      project(c, b, h),
      project(c, d, h),
      project(a, d, h),
    ].join(" ");
  function panel(
    a: number,
    b: number,
    c: number,
    d: number,
    h: number,
    top: number,
  ) {
    return [
      project(a, b, h),
      project(c, d, h),
      project(c, d, top),
      project(a, b, top),
    ].join(" ");
  }
  return (
    <g>
      <defs>
        <linearGradient id={id + "deck"} x2=".85" y2=".7">
          <stop stopColor="#f2f5f8" />
          <stop offset="1" stopColor="#d4dfe9" />
        </linearGradient>
        <linearGradient id={id + "lid"} x2=".3" y2="1">
          <stop stopColor="#ffbf78" />
          <stop offset="1" stopColor="#ff9148" />
        </linearGradient>
        <filter
          id={id + "softEdge"}
          x="-40%"
          y="-40%"
          width="180%"
          height="180%"
        >
          <feGaussianBlur stdDeviation="12" />
        </filter>
      </defs>
      <rect width="960" height="640" fill={"url(#" + id + "deck)"} />
      <polygon
        filter={"url(#" + id + "softEdge)"}
        points={rect(0.01, 0, 0.62, 0.4, -0.014)}
        fill="#213957"
        opacity=".32"
      />
      <polygon points={panel(0, 0, 0.6, 0, -0.012, 0)} fill="#344d66" />
      <polygon
        points={panel(x < 0 ? 0 : 0.6, 0, x < 0 ? 0 : 0.6, 0.4, -0.012, 0)}
        fill="#293f56"
      />
      <polygon points={rect(0, 0, 0.6, 0.4, 0)} fill="#41627c" />
      {Array.from({ length: 13 }, (_, i) => (
        <g key={i} fill="none" stroke="#c9e5ec" opacity=".25">
          <polyline
            points={[project(i * 0.05, 0, 0), project(i * 0.05, 0.4, 0)].join(
              " ",
            )}
          />
          {i < 9 && (
            <polyline
              points={[project(0, i * 0.05, 0), project(0.6, i * 0.05, 0)].join(
                " ",
              )}
            />
          )}
        </g>
      ))}
      <polygon
        filter={"url(#" + id + "softEdge)"}
        points={rect(0.18, 0.12, 0.46, 0.32, 0)}
        fill="#0c203c"
        opacity=".65"
      />
      <polygon
        points={panel(
          x < 0 ? 0.18 : 0.42,
          0.13,
          x < 0 ? 0.18 : 0.42,
          0.3,
          0,
          0.15,
        )}
        fill="#aa4827"
      />
      <polygon points={panel(0.18, 0.13, 0.42, 0.13, 0, 0.15)} fill="#ea6933" />
      <polygon
        points={rect(0.18, 0.13, 0.42, 0.3, 0.15)}
        fill={"url(#" + id + "lid)"}
      />
      <polygon
        points={rect(0.277, 0.13, 0.323, 0.3, 0.15)}
        fill="#ffd2a8"
        opacity=".85"
      />
      <polygon
        points={panel(0.277, 0.13, 0.323, 0.13, 0.1, 0.15)}
        fill="#ffb97e"
      />
      <polygon
        points={panel(0.334, 0.13, 0.399, 0.13, 0.023, 0.068)}
        fill="#ffefd8"
      />
      {Array.from({ length: 10 }, (_, i) => (
        <polygon
          key={i}
          points={panel(
            0.34 + i * 0.005,
            0.13,
            0.341 + i * 0.005 + (i % 3) * 0.001,
            0.13,
            0.031,
            0.059,
          )}
          fill="#4f3841"
        />
      ))}
    </g>
  );
}
