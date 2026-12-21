import { decodeSharp, depthSorter, type Direction } from "./splat-data";
let sort: ReturnType<typeof depthSorter>;
type Task =
  | { buffer: ArrayBuffer; labels?: Uint8Array }
  | { direction: Direction; axes?: number[][] };
self.onmessage = ({ data }: { data: Task }) => {
  try {
    if ("buffer" in data) {
      const { pixels, positions, info } = decodeSharp(data.buffer);
      if (data.labels) {
        if (data.labels.length !== info.count)
          throw new Error("Gaussian groups do not match the PLY.");
        data.labels.forEach((id, i) => (pixels[i * 12 + 11] = id));
      }
      sort = depthSorter(positions, data.labels);
      const order = sort([0, 0, -1]);
      self.postMessage(
        { pixels, info, order },
        { transfer: [pixels.buffer, order.buffer] },
      );
    } else {
      const order = sort(data.direction, data.axes);
      self.postMessage({ order }, { transfer: [order.buffer] });
    }
  } catch (error) {
    self.postMessage({
      error: error instanceof Error ? error.message : "Could not read scene.",
    });
  }
};
