export interface Stop {
  id: string;
  latitude: number;
  longitude: number;
}

export function validPoint({ latitude, longitude }: Stop) {
  return (
    Math.abs(latitude) <= 90 &&
    Math.abs(longitude) <= 180 &&
    Number.isFinite(latitude) &&
    Number.isFinite(longitude)
  );
}

export function haversine(a: Stop, b: Stop) {
  if (!validPoint(a) || !validPoint(b)) throw new RangeError("Invalid coordinates");
  const rad = Math.PI / 180;
  const h =
    Math.sin(((b.latitude - a.latitude) * rad) / 2) ** 2 +
    Math.cos(a.latitude * rad) *
      Math.cos(b.latitude * rad) *
      Math.sin(((b.longitude - a.longitude) * rad) / 2) ** 2;
  return 12742.0176 * Math.asin(Math.sqrt(Math.min(1, h)));
}

// Open path. Index zero is fixed and the last stop can change.
export function planVisits(start: Stop, visits: readonly Stop[]) {
  const points = [start, ...visits];
  if (new Set(points.map((p) => p.id)).size !== points.length) throw new Error("Duplicate stop");
  const distances = points.map((a) => points.map((b) => haversine(a, b)));
  const original = points.map((_, i) => i);
  const remaining = new Set(original.slice(1));
  const greedy = [0];
  while (remaining.size) {
    const row = distances[greedy[greedy.length - 1]];
    let next = -1;
    for (const i of remaining) if (next < 0 || row[i] < row[next]) next = i;
    greedy.push(next);
    remaining.delete(next);
  }

  function improve(seed: number[]) {
    const path = seed.slice();
    // Reversing a segment preserves all interior distances. Check only its edges.
    for (;;) {
      let gain = 1e-9,
        left = 0,
        right = 0;
      for (let i = 1; i < path.length - 1; i++) {
        for (let j = i + 1; j < path.length; j++) {
          const a = path[i - 1],
            b = path[i],
            c = path[j],
            d = path[j + 1];
          const delta =
            distances[a][b] - distances[a][c] + (d === undefined ? 0 : distances[c][d] - distances[b][d]);
          if (delta > gain) {
            gain = delta;
            left = i;
            right = j;
          }
        }
      }
      if (!left) return path;
      path.splice(left, right - left + 1, ...path.slice(left, right + 1).reverse());
    }
  }

  function measure(path: number[]) {
    const legs = path.map((p, i) => (i ? distances[path[i - 1]][p] : 0));
    return { stops: path.map((i) => points[i]), legs, km: legs.reduce((s, n) => s + n, 0) };
  }
  const baseline = measure(original);
  const optimized = [improve(greedy), improve(original)]
    .map(measure)
    .reduce((best, route) => (route.km < best.km ? route : best), baseline);
  return { baseline, optimized, greedy: measure(greedy) };
}

export function toGpx(stops: readonly Stop[]) {
  function point(p: Stop, i: number, tag: string) {
    if (!validPoint(p)) throw new RangeError("Invalid coordinates");
    const name = p.id.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
    return `<${tag} lat="${p.latitude}" lon="${p.longitude === 180 ? -180 : p.longitude}"><name>${i}. ${name}</name></${tag}>`;
  }
  return `<?xml version="1.0" encoding="UTF-8"?>
<gpx xmlns="http://www.topografix.com/GPX/1/1" version="1.1" creator="Demeter">
${stops.map((p, i) => point(p, i, "wpt")).join("\n")}
<rte><name>Demeter field visits</name>
${stops.map((p, i) => point(p, i, "rtept")).join("\n")}
</rte></gpx>`;
}
