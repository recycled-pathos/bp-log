// Live camera with a guide frame matching the monitor's display; crops exactly what's inside the frame.
let stream = null;

export async function startCamera(video) {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error(window.isSecureContext
      ? "This browser has no camera access."
      : "Camera needs a secure (https) connection.");
  }
  stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 } },
  });
  video.srcObject = stream;
  await video.play();
}

export function stopCamera(video) {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
}

/** Position the guide frame (and its digit-slot hints) for the display aspect ratio. Returns the frame rect. */
export function layoutGuide(container, guide, slotsEl, layout) {
  const W = container.clientWidth, H = container.clientHeight;
  const aspect = layout.display.aspect;
  let w = W * 0.82, h = w / aspect;
  if (h > H * 0.5) { h = H * 0.5; w = h * aspect; }
  const rect = { x: (W - w) / 2, y: (H - h) / 2 - H * 0.04, w, h };
  Object.assign(guide.style, { left: `${rect.x}px`, top: `${rect.y}px`, width: `${w}px`, height: `${h}px` });

  slotsEl.replaceChildren();
  for (const field of Object.values(layout.fields)) {
    for (const [x, y, sw, sh] of field.slots) {
      const d = document.createElement("div");
      d.className = "slot";
      Object.assign(d.style, { left: `${x * 100}%`, top: `${y * 100}%`, width: `${sw * 100}%`, height: `${sh * 100}%` });
      slotsEl.append(d);
    }
  }
  return rect;
}

/** Crop the guide-frame region (CSS px of the video element, object-fit: cover) into a canvas. */
export function captureCrop(video, rect, outW, outH) {
  const vw = video.videoWidth, vh = video.videoHeight;
  const ew = video.clientWidth, eh = video.clientHeight;
  const scale = Math.max(ew / vw, eh / vh);
  const offX = (ew - vw * scale) / 2, offY = (eh - vh * scale) / 2;
  const sx = (rect.x - offX) / scale, sy = (rect.y - offY) / scale;
  const sw = rect.w / scale, sh = rect.h / scale;

  const c = document.createElement("canvas");
  c.width = outW;
  c.height = outH;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(video, sx, sy, sw, sh, 0, 0, outW, outH);
  return c;
}
