export type Pixel = [number, number];
export type Landmark = {
  obs: Record<string, Pixel>;
  xyz?: number[];
  stderr?: number[];
  issues: string[];
  errors?: Record<string, number>;
  projected?: Record<string, Pixel>;
};
export type VideoReview = {
  schema: "robovision/video-survey/1";
  size: Pixel;
  frames: number[];
  views: { k: number[]; pos: number[]; R: number[][] }[];
  landmarks: Landmark[];
  refinement?: {
    tracks: number;
    before_px: number;
    after_px: number;
    depth_samples: number;
    before_rgb?: number;
    after_rgb?: number;
  };
  holdout: null | {
    frame: number;
    nearest_frame: number;
    rgb_mae: number;
    nearest_rgb_mae: number;
  };
};
export type Evidence = {
  report: VideoReview;
  photos: Blob[];
  comparison?: Blob[];
};

export function reviewLimit(name: string) {
  if (name === "review.json") return 512 * 1024;
  if (/^(view-([0-9]|[12][0-9]|3[01])|held|predicted)\.jpg$/.test(name))
    return 2 * 1024 * 1024;
  return 0;
}

const finite = (values: number[], n: number) =>
  Array.isArray(values) && values.length === n && values.every(Number.isFinite);
const probability = (v: number) => Number.isFinite(v) && v >= 0 && v <= 1;
export function evidence(
  files: Record<string, Uint8Array>,
  frames: number[],
  count: number,
): Evidence | undefined {
  const fail = () => {
    throw Error("Invalid survey evidence");
  };
  if (!files["review.json"]) {
    if (count) fail();
    return;
  }
  const report: VideoReview = JSON.parse(
    new TextDecoder().decode(files["review.json"]),
  );
  const { size, landmarks, views, holdout } = report;
  if (
    report.schema !== "robovision/video-survey/1" ||
    JSON.stringify(report.frames) !== JSON.stringify(frames) ||
    !finite(size, 2) ||
    !size.every((v) => Number.isInteger(v) && v > 0 && v <= 768) ||
    !Array.isArray(views) ||
    views.length !== frames.length ||
    views.some(
      (v) =>
        !finite(v.k, 4) ||
        v.k[0] <= 0 ||
        v.k[1] <= 0 ||
        !finite(v.pos, 3) ||
        !Array.isArray(v.R) ||
        v.R.length !== 3 ||
        !v.R.every((r) => finite(r, 3)),
    ) ||
    !Array.isArray(landmarks) ||
    landmarks.length > 96 ||
    count !== 1 + frames.length + (holdout ? 2 : 0)
  )
    fail();
  const fit = report.refinement;
  if (
    fit !== undefined &&
    (!fit ||
      ![fit.before_px, fit.after_px].every(
        (x) => Number.isFinite(x) && x >= 0,
      ) ||
      ![fit.tracks, fit.depth_samples].every(
        (x) => Number.isInteger(x) && x > 0,
      ) ||
      (holdout &&
        (!probability(fit.before_rgb!) || !probability(fit.after_rgb!))))
  )
    fail();
  for (const t of landmarks) {
    if (
      !Array.isArray(t.issues) ||
      t.issues.some((x) => typeof x !== "string") ||
      !t.obs ||
      Array.isArray(t.obs) ||
      typeof t.obs !== "object" ||
      Object.entries(t.obs).some(
        ([i, p]) =>
          !Object.hasOwn(views, i) ||
          i === "length" ||
          !finite(p, 2) ||
          p.some((v, j) => v < 0 || v >= size[j]),
      ) ||
      (t.xyz !== undefined && (!finite(t.xyz, 3) || !t.stderr)) ||
      (t.stderr !== undefined &&
        (!finite(t.stderr, 3) || t.stderr.some((x) => x < 0))) ||
      (!t.issues.length && (!t.xyz || Object.keys(t.obs).length < 3)) ||
      (t.errors &&
        Object.values(t.errors).some((e) => !Number.isFinite(e) || e < 0)) ||
      (t.projected && Object.values(t.projected).some((p) => !finite(p, 2)))
    )
      fail();
  }
  function jpeg(name: string) {
    const raw = files[name + ".jpg"];
    if (!raw || raw[0] !== 255 || raw[1] !== 216) fail();
    return new Blob([raw as Uint8Array<ArrayBuffer>], { type: "image/jpeg" });
  }
  const photos = frames.map((_, i) => jpeg("view-" + i));
  if (holdout) {
    if (
      !Number.isInteger(holdout.frame) ||
      holdout.frame <= frames[0] ||
      holdout.frame >= frames.at(-1)! ||
      frames.includes(holdout.frame) ||
      !frames.includes(holdout.nearest_frame) ||
      !probability(holdout.rgb_mae) ||
      !probability(holdout.nearest_rgb_mae)
    )
      fail();
    return { report, photos, comparison: [jpeg("held"), jpeg("predicted")] };
  }
  return { report, photos };
}
