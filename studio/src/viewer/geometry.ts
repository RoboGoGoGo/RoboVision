import type { Matrix, Box, Triple, SourceCamera } from "../types";
export type Layer = "texture" | "clay" | "wire" | "proxy";
export type Part = {
  backgroundTransform?: Matrix;
  name: string;
  model?: string;
  boxes: Box[];
  position: Triple;
  yaw: number;
};
export type Asset = {
  parts: Part[];
  source?: SourceCamera;
  cameras?: Matrix[];
  first?: Matrix;
  direction?: Triple;
  floor?: boolean;
};
export type Settings = {
  roomView?: "all" | "background" | "objects";
  lift?: number;
  layer: Layer;
  path: boolean;
  spin: boolean;
  highlight?: string;
  isolated: boolean;
};
export type ViewerHandle = {
  render: (opts: Settings) => void;
  reset: () => void;
  dispose: () => void;
  download: (name: string) => void;
};
export function direction(key: string): Triple {
  const views: Record<string, Triple> = {
    flashlight: [-0.36, -1, 0.8],
    chair: [-0.58, -1, 0.35],
    truck: [0.866, -0.5, 0.4],
    motor_vehicle: [0.5, -0.866, 0.4],
    ball: [0.35, -1, 0.8],
    teddy_bear: [-0.24, -1, 0.25],
    pot: [0.08, -1, 0.84],
    telephone: [0, -1, 1.4],
    helicopter: [0.3, -1, 0.54],
    cap_headwear: [0.75, -1, 0.57],
  };
  return views[key] ?? [0.22, -1, 0.53];
}
