export function sharpFixture(views = []) {
  const header = new TextEncoder().encode(`ply
format binary_little_endian 1.0
${views.map((view) => "comment robovision_view " + view + "\n").join("")}element vertex 1
property float x
property float y
property float z
property float f_dc_0
property float f_dc_1
property float f_dc_2
property float opacity
property float scale_0
property float scale_1
property float scale_2
property float rot_0
property float rot_1
property float rot_2
property float rot_3
element extrinsic 16
property float extrinsic
element intrinsic 9
property float intrinsic
element image_size 2
property uint image_size
element frame 2
property int frame
element disparity 2
property float disparity
element color_space 1
property uchar color_space
element version 3
property uchar version
end_header
`);
  const buffer = new ArrayBuffer(header.length + 56 + 128);
  new Uint8Array(buffer).set(header);
  const vertex = new DataView(buffer, header.length);
  [1, 2, 3, 0, 0, 0, 0, Math.log(2), 0, 0, 1, 0, 0, 1].forEach((n, i) =>
    vertex.setFloat32(i * 4, n, true),
  );
  const camera = new DataView(buffer, header.length + 56);
  camera.setFloat32(64, 202, true);
  camera.setUint32(100, 256, true);
  camera.setUint32(104, 192, true);
  return { buffer, vertex, camera };
}
