export const videoFormats = new Map([
  ["video/mp4", "mp4"],
  ["video/quicktime", "mov"],
  ["video/webm", "webm"],
  ["video/x-msvideo", "avi"],
  ["video/x-m4v", "m4v"],
]);
export function videoMime(file: File) {
  if (videoFormats.has(file.type)) return file.type;
  const extension = file.name.split(".").pop()?.toLowerCase();
  for (const [mime, ext] of videoFormats) if (extension === ext) return mime;
}
export const videoLimit = 128;
export const photoLimit = 16;
