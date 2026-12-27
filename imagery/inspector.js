// Offline only. The feature collection is embedded because browsers restrict file URLs.
(() => {
  const source = JSON.parse(document.getElementById("cell-data").textContent);
  const {features, ...provenance} = source;
  const [width, height] = source.grid.size;
  const find = id => document.getElementById(id);
  const text = (id, value) => { find(id).textContent = value; };
  const percent = value => value == null ? "Unknown" : (value * 100).toFixed(1) + "%";
  const number = value => value.toLocaleString("en-US");
  const areas = document.querySelectorAll(".tile");
  const select = find("cell");
  const note = find("note");
  const drafts = new Map();
  let selected = null;

  for (const feature of features) {
    select.add(new Option(feature.id, feature.id));
  }

  function show(id) {
    if (selected) drafts.set(selected.id, note.value);
    selected = features.find(item => item.id === id);
    select.value = id;
    note.value = drafts.get(id) || "";
    find("local").hidden = !selected;
    for (const tile of areas) {
      const mark = tile.querySelector(".mark");
      mark.hidden = !selected;
      if (!selected) continue;
      const [x, y, endX, endY] = selected.properties.window;
      Object.assign(mark.style, {
        left: x / width * 100 + "%", top: y / height * 100 + "%",
        width: (endX - x) / width * 100 + "%", height: (endY - y) / height * 100 + "%"
      });
    }
    if (!selected) return;
    const p = selected.properties;
    const c = p.raw_counts;
    const m = p.metrics;
    const role = document.querySelector('input[name="date"]:checked').id.slice(-1);
    const date = source.observations[role].acquired;
    const scene = p.scene_pixels[role];
    text("location", "Cell " + id + " · " + date);
    text("scene", percent(scene.usable / c.total_pixels) + " usable at " + role +
      " · " + number(scene.cloud) + " cloud pixels · " + number(scene.shadow) + " shadow pixels");
    text("ab", percent(m.coverage_ab));
    text("ab-count", number(c.usable_ab_pixels) + " of " + number(c.total_pixels) + " pixels");
    text("follow", percent(m.coverage_followup));
    text("follow-count", number(c.visible) + " of " + number(c.flagged) + " flagged pixels");
    text("persistent", percent(m.persistence));
    text("persistent-count", c.visible ? number(c.persistent) + " of " + number(c.visible) +
      " visible" + (p.observed_persistent_hectares == null ? "" :
        " · " + p.observed_persistent_hectares.toFixed(2) + " ha") : "No visible candidates");
    const h = p.hidden_by;
    text("hidden-reasons", c.flagged === c.visible ? "" :
      "Hidden at C · " + h.cloud + " cloud, " + h.shadow + " shadow, " +
      h.other + " other excluded, " + h.missing_spectrum + " missing spectral samples.");
    text("why", m.hold_reasons.join(" ") || (c.flagged ?
      "This cell meets the coverage checks." : "No initial candidate here. Keep the case open for review."));
  }

  for (const tile of areas) {
    const mark = document.createElement("span");
    mark.className = "mark";
    mark.hidden = true;
    tile.append(mark);
    tile.addEventListener("click", event => {
      const rect = tile.getBoundingClientRect();
      const x = Math.min(width - 1, Math.max(0, Math.floor((event.clientX - rect.left) * width / rect.width)));
      const y = Math.min(height - 1, Math.max(0, Math.floor((event.clientY - rect.top) * height / rect.height)));
      const match = features.find(({properties: {window: [l, t, r, b]}}) =>
        l <= x && x < r && t <= y && y < b);
      show(match.id);
    });
  }
  select.addEventListener("change", () => show(select.value));
  document.querySelectorAll('input[name="date"]').forEach(input =>
    input.addEventListener("change", () => show(select.value)));
  function shortcut(id, measure) {
    const best = features.reduce((a, b) => measure(a.properties.raw_counts) >=
      measure(b.properties.raw_counts) ? a : b);
    find(id).disabled = measure(best.properties.raw_counts) === 0;
    find(id).addEventListener("click", () => show(best.id));
  }
  shortcut("obscured", c => c.flagged - c.visible);
  shortcut("changed", c => c.persistent);

  find("export-cell").addEventListener("click", () => {
    if (!selected) return;
    const payload = {...provenance, features: [selected], annotation: {
      kind: "reviewer_note", note: note.value.trim(),
      viewed_role: document.querySelector('input[name="date"]:checked').id.slice(-1),
      exported_utc: new Date().toISOString()
    }};
    const file = new Blob([JSON.stringify(payload, null, 2)], {type: "application/geo+json"});
    const link = document.createElement("a");
    link.download = source.case_id + "-" + selected.id + ".geojson";
    link.href = URL.createObjectURL(file);
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  });
  find("inspector").hidden = false;
  document.body.classList.add("interactive");
  show(select.value);
})();
