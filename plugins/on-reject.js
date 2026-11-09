(() => {
  const POLL_MS = 250;

  // Plugins re-run per annotation; drop the previous run's timer.
  clearInterval(window.__effsamOnRejectTimer);

  let annotationId = null; // the annotation `pending` belongs to
  let pending = new Set(); // ids of the predictions pending at the last poll

  window.__effsamOnRejectTimer = setInterval(() => {
    const annotation = LSI.annotation;
    if (!annotation) return;
    if (annotation.id !== annotationId) {
      annotationId = annotation.id;
      pending = new Set();
    }

    const current = new Set(annotation.suggestions.keys());
    const gone = [...pending].filter((id) => !current.has(id));
    pending = current;
    if (current.size || !gone.length) return; // still pending, or nothing was

    // Accepting keeps the prediction's id for the new region (ids may carry an "#<annotation>" suffix).
    const base = (id) => String(id).split("#")[0];
    const goneIds = new Set(gone.map(base));
    const accepted = annotation.regions.some((r) => goneIds.has(base(r.id)));
    if (!accepted) annotation.deleteAllDynamicregions();
  }, POLL_MS);
})();
