// Shared by the pages (placeholder FIT). Charts are drawn to the width they really have, so their text keeps its size on a phone.
function roomFor(id, full) {                    // drawing width: the box's inner width in pixels, at most `full`
  if (typeof getComputedStyle !== "function") return full;      // no browser: a page run by its test
  const e = document.getElementById(id), s = getComputedStyle(e), w = e.clientWidth - parseFloat(s.paddingLeft) - parseFloat(s.paddingRight);
  return w > 0 ? Math.max(230, Math.min(full, Math.round(w))) : full;
}
function onRedraw(draw) {                       // call draw again when the width or the light or dark setting changes
  if (typeof addEventListener !== "function") return;
  let w = innerWidth; addEventListener("resize", () => { if (innerWidth !== w) { w = innerWidth; draw(); } });
  matchMedia("(prefers-color-scheme:dark)").addEventListener("change", draw);
}
