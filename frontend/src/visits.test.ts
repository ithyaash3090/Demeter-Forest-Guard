import { expect, it } from "vitest";
import { haversine, planVisits, toGpx } from "./visits";

const start = { id: "Office", latitude: 0, longitude: 0 };
const a = { ...start, id: "A", longitude: 1 };
const b = { ...start, id: "B", latitude: 2 };
const c = { ...start, id: "C", longitude: 3 };

it("measures great-circle kilometres across the date line and at antipodes", () => {
  expect(haversine(start, a)).toBeCloseTo(111.195, 3);
  expect(haversine({ ...a, longitude: 179 }, { ...b, latitude: 0, longitude: -179 })).toBeCloseTo(222.39, 2);
  expect(haversine(start, { ...a, longitude: 180 })).toBeCloseTo(20015.114, 2);
});

it("improves nearest neighbour while keeping an open path and original order", () => {
  const result = planVisits(start, Object.freeze([c, a, b]));
  expect(result.baseline.stops).toEqual([start, c, a, b]);
  expect(result.greedy.stops).toEqual([start, a, c, b]);
  expect(result.optimized.stops).toEqual([start, b, a, c]);
  expect(result.optimized.km).toBeLessThan(result.greedy.km);
  expect(result.optimized.km).toBeCloseTo(693.41, 2);
  expect(planVisits(start, [b, a, c]).optimized.km).toBeLessThanOrEqual(result.optimized.km);
});

it("handles empty, single and co-located cases and rejects invalid inputs", () => {
  expect(planVisits(start, []).optimized.km).toBe(0);
  expect(planVisits(start, [a]).optimized.km).toBe(haversine(start, a));
  expect(planVisits(start, [a, { ...a, id: "D" }]).optimized.legs).toEqual([0, haversine(start, a), 0]);
  expect(() => planVisits(start, [a, a])).toThrow();
  for (const latitude of [91, -91, NaN, Infinity])
    expect(() => planVisits({ ...start, latitude }, [])).toThrow();
  expect(() => planVisits(start, [{ ...a, longitude: 181 }])).toThrow();
});

it("writes ordered GPX 1.1 waypoints and route points with escaped names", () => {
  const xml = new DOMParser().parseFromString(toGpx([start, { ...a, id: "A & <B>" }]), "application/xml");
  expect(xml.documentElement.namespaceURI).toBe("http://www.topografix.com/GPX/1/1");
  for (const tag of ["wpt", "rtept"]) {
    const nodes = Array.from(xml.getElementsByTagName(tag));
    expect(nodes.map((n) => n.textContent)).toEqual(["0. Office", "1. A & <B>"]);
    expect(nodes[1].getAttribute("lon")).toBe("1");
  }
});
