import { Box, Camera } from "lucide-react";
import type { Scan } from "../types";
export function Thumb({
  scan,
  source = false,
  overview = false,
}: {
  scan: Scan;
  source?: boolean;
  overview?: boolean;
}) {
  const url = source
    ? scan.original
    : overview
      ? (scan.overview ?? scan.thumb)
      : scan.thumb;
  return url ? (
    <img
      className={"object-img" + (source ? " source" : "")}
      alt={
        source ? "Source crop of " + scan.name : "Reconstructed " + scan.name
      }
      src={url}
      loading="lazy"
      decoding="async"
    />
  ) : (
    <div className="no-thumb">
      {source ? <Camera size={32} /> : <Box size={40} />}
      <small>{source ? "No source crop" : "Open 3D model"}</small>
    </div>
  );
}
