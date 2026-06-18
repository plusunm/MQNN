/** Shared page bootstrap for Frontend OS sub-modules */
function bootPage(file, title, renderFn) {
  mountNav(file);
  const titleEl = document.getElementById("pageTitle");
  if (titleEl) titleEl.textContent = title;
  MQNN.subscribe((s) => {
    const el = document.getElementById("app");
    el.innerHTML = renderFn(s);
    if (typeof renderFn.post === "function") renderFn.post(s.canonical);
  });
}
