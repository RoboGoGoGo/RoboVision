import { decodeSharp, depthSorter, type Direction } from "./splat-data";
let sort: ReturnType<typeof depthSorter>;
self.onmessage = ({ data }: { data: ArrayBuffer | Direction }) => {
  try {
    if (data instanceof ArrayBuffer) {
      const { pixels, positions, info } = decodeSharp(data);
      sort = depthSorter(positions);
      const order = sort([0, 0, -1]);
      self.postMessage(
        { pixels, info, order },
        { transfer: [pixels.buffer, order.buffer] },
      );
    } else {
      const order = sort(data);
      self.postMessage({ order }, { transfer: [order.buffer] });
    }
  } catch (error) {
    self.postMessage({
      error: error instanceof Error ? error.message : "Could not read scene.",
    });
  }
};
