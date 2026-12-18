import { median, pretty, type ScanDetails } from "../types.ts";
import { doc, num, rows, str, type Doc } from "./files.ts";

const strings = (item: unknown) =>
  rows(item)
    .map((v) => str(v))
    .filter(Boolean);
const percent = (item: unknown) => {
  const n = num(item);
  return n !== null && n >= 0 && n <= 1 ? n : null;
};

export function productName(twin: Doc) {
  switch (twin.selection) {
    case "requested":
      return "Selected reference";
    case "appearance":
      return "Appearance match";
    case "shape_substitute":
      return "Shape substitute";
    case "dimensions":
      return "Dimension match";
    case "metric_profile":
      return "Measured profile";
    case "box_fit":
      return "Fitted box";
    case "depth_blocks":
      return "Fitted blocks";
    case "cylinder_fit":
      return "Fitted cylinder";
    default:
      return pretty(str(twin.selection)) || undefined;
  }
}

export function productFrames(fusion: Doc) {
  const twin = doc(fusion.twin);
  return !twin.selection || !!twin.tracking || !!fusion.source_recording;
}

export function productDetails(twin: Doc): ScanDetails["product"] {
  if (!productName(twin)) return;
  const metrics = doc(twin.metrics),
    orbit = doc(metrics.orbit);
  const fit = doc(orbit.profile_fit);
  return {
    reference: str(twin.reference),
    palette: str(twin.palette),
    pose: str(twin.pose_source),
    heading: str(twin.heading),
    prompt: str(doc(twin.detection).prompt),
    warnings: strings(twin.warnings),
    preserved: strings(twin.retained_metal_finishes),
    overlap: percent(metrics.mask_iou),
    sourceOverlap: percent(metrics.source_box_iou),
    original: percent(fit.original_iou),
    parallax: num(orbit.parallax_deg),
    stopper: num(fit.stopper_diameter_m),
    candidates: rows(twin.candidates)
      .slice(0, 16)
      .map(doc)
      .filter((c) => str(c.reference))
      .map((c) => ({
        reference: str(c.reference),
        profile: percent(c.profile_iou),
        color: percent(c.color_agreement),
        projection: median(
          rows(c.projection_iou)
            .map(percent)
            .filter((v) => v !== null),
        ),
        score: num(c.score),
        compatible:
          typeof c.compatible === "boolean" ? c.compatible : undefined,
      })),
  };
}

// These later views belong to a single video and a specific saved fit.
// A mismatched or incomplete sidecar must never become the library score.
export function orbitReview(
  report: Doc,
  digest: string | undefined,
  review: Doc,
) {
  const fusion = doc(report.fusion),
    twin = doc(fusion.twin);
  const frames = rows(doc(fusion.sweep).video_frames);
  const targets = rows(review.targets);
  if (
    !digest ||
    review.schema !== "robovision/product-checks/1" ||
    twin.pose_source !== "joint_profile_da3" ||
    !twin.tracking ||
    review.scan_sha256 !== digest ||
    review.glb_sha256 !== doc(report.sha256)["model.glb"] ||
    !["checks.webp", "colors.webp"].every((name) =>
      /^[a-f0-9]{64}$/.test(str(doc(review.sha256)[name])),
    ) ||
    !str(review.sequence) ||
    (num(review.fps) ?? 0) <= 0 ||
    frames.length < 3 ||
    frames.length !== report.views ||
    JSON.stringify(frames) !== JSON.stringify(review.inputs) ||
    targets.length !== 24
  )
    return;
  let last = -1;
  const later = (item: unknown) => {
    const index = num(item);
    if (index === null || !Number.isSafeInteger(index) || index <= last)
      return false;
    last = index;
    return true;
  };
  if (
    frames.every(later) &&
    targets.map(doc).every((t) => later(t.frame) && percent(t.iou) !== null)
  )
    return review;
}
