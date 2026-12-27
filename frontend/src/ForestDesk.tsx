import { useEffect, useState, type FormEvent } from "react";
import { Trees } from "lucide-react";
import { actions } from "./decisions";
import "./forest.css";

const states = {
	candidate: "Possible clearing",
	open: "Open review",
	cloud_hold: "Needs imagery",
	no_baseline: "No eligible forest",
};
const labels: Record<string, string> = {
	crosscheck: "External alert overlap",
	glad: "GLAD Landsat",
	radd: "RADD radar alerts",
	loss: "Possible clearing",
	forest: "Baseline forest",
	excluded: "Unobserved forest",
	ndvi: "NDVI decline",
	nbr: "NBR decline",
	history: "Hansen loss through 2024",
	reference: "PRODES 2024",
	alerts: "DETER observations",
	fire: "VIIRS fire points",
	modis: "MODIS fire points",
	protected: "Conservation units",
	indigenous: "Indigenous lands",
	vv: "Radar VV decline",
	vh: "Radar VH decline",
};
type Metrics = {
	baseline: number;
	crosscheck?: number | null;
	usable: number;
	status: keyof typeof states;
	loss: number | null;
	mean_ndvi_drop: number | null;
	mean_nbr_drop: number | null;
	sha256: string;
};
type Queue = {
	sites: Record<string, Metrics>;
	evaluation: { test: { precision: number; recall: number } };
};
type Records = {
	pixels: number;
	records: { id: string; name: string; date: string | null }[];
};
type Feed = {
	version: string;
	dates: string[];
	pixels: number;
	high_pixels: number;
};
type Case = {
	evidence: string;
	report: {
		site: string;
		split: string;
		metrics: Metrics;
		layers: Record<string, string>;
		frames: { role: string; acquired: string; stac_id: string }[];
		model_sha256: string;
		context: {
			glad?: Feed;
			radd?: Feed;
			alerts: Records;
			protected: Records;
			indigenous: Records;
			fire: { properties: { acquired: string } }[] | null;
			modis?: { properties: { acquired: string } }[] | null;
			modis_missing?: number[];
			clear_pixels?: Record<string, number>;
			radar?: {
				usable?: number;
				terrain_excluded?: number;
				orbit: [number, string];
				frames: { acquired: string }[];
			};
		};
	};
	history: {
		id: number;
		action: keyof typeof actions;
		reason: string;
		reviewer: string;
		recorded: string;
		hash: string;
		notes: string;
	}[];
	feedback?: {
		id: number;
		reviewer: string;
		classification: string;
		notes: string;
		not_training_label: boolean;
		recorded: string;
	}[];
};
const area = (n: number | null) =>
	n === null ? "Unavailable" : (n / 100).toFixed(2) + " ha";
const count = (n: number) => n.toLocaleString("en");

function buildForestHtml(id: string, data: Case) {
	const r = data.report;
	const m = r.metrics;
	const c = r.context;
	const doc = document.implementation.createHTMLDocument(`Demeter Forest · ${id}`);
	const charset = doc.createElement("meta");
	charset.setAttribute("charset", "utf-8");
	const csp = doc.createElement("meta");
	csp.httpEquiv = "Content-Security-Policy";
	csp.content = "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'";
	const viewport = doc.createElement("meta");
	viewport.name = "viewport";
	viewport.content = "width=device-width, initial-scale=1";
	doc.head.prepend(charset, csp, viewport);
	doc.documentElement.lang = "en";
	const add = (tag: string, text: string, parent: HTMLElement = doc.body) => {
		const el = doc.createElement(tag);
		el.textContent = text;
		parent.append(el);
		return el;
	};
	add("style", "body{margin:auto;max-width:52rem;padding:24px;font:15px/1.5 system-ui;color:#153c30;overflow-wrap:anywhere}h2{margin-top:1.4em;border-top:1px solid #bfd5c9;padding-top:.6em}article{border-left:3px solid #087d80;padding-left:12px;margin-bottom:10px}", doc.head);
	add("h1", `Forest Evidence · ${id}`);
	add("p", `Status: ${states[m.status]} · Split: ${r.split} · Evidence SHA-256: ${data.evidence}`);
	add("p", `Model SHA-256: ${r.model_sha256} · Uncertainty: Uncalibrated detector; missed clearings are common and flags do not establish cause or legality.`);
	add("h2", "Source IDs and Acquisition Dates");
	for (const fr of r.frames) add("p", `${fr.role} · ${fr.acquired} · ${fr.stac_id}`);
	add("h2", "Exclusions and Unobserved Forest");
	add("p", `Excluded forest pixels: ${count(m.baseline - m.usable)} (${count(m.usable)} scored of ${count(m.baseline)} baseline pixels)`);
	if (c.radar?.terrain_excluded != null) add("p", `Radar terrain exclusions: ${count(c.radar.terrain_excluded)} · Comparable pixels: ${count(c.radar.usable ?? 0)}`);
	if (c.modis_missing?.length) add("p", `MODIS gap years: ${c.modis_missing.join(", ")}`);
	add("h2", "Decision History");
	if (!data.history.length) add("p", "No decisions recorded.");
	for (const row of data.history) {
		const entry = add("article", "");
		add("strong", `${actions[row.action]} · ${row.reviewer}`, entry);
		add("p", `${row.recorded} · Evidence ${row.hash}`, entry);
		add("p", `${row.reason} ${row.notes}`.trim(), entry);
	}
	add("h2", "Reviewer Feedback (Separate from Training Labels)");
	add("p", "Stored strictly separate from ML training labels (not_training_label=true).");
	const fbRows = data.feedback ?? [];
	if (!fbRows.length) add("p", "No reviewer feedback recorded.");
	for (const fb of fbRows) {
		const entry = add("article", "");
		add("strong", `${fb.classification} · ${fb.reviewer}`, entry);
		add("p", `${fb.recorded} · Not a training label`, entry);
		if (fb.notes) add("p", fb.notes, entry);
	}
	return `<!doctype html>\n${doc.documentElement.outerHTML}`;
}

export function ForestDesk() {
	const [queue, setQueue] = useState<Queue>();
	const [error, setError] = useState(false);
	const [id, setId] = useState(
		new URLSearchParams(location.search).get("case") || "BR051",
	);
	const [query, setQuery] = useState("");
	const [filter, setFilter] = useState("");
	useEffect(() => {
		fetch("/forest/index", { cache: "no-store" })
			.then((r) => r.json())
			.then(setQueue)
			.catch(() => setError(true));
	}, []);
	if (error)
		return (
			<p role="alert">
				Forest evidence unavailable. Check the local forest service.
			</p>
		);
	if (!queue) return <p>Loading verified forest records…</p>;
	const rows = Object.entries(queue.sites)
		.filter(
			([k, v]) =>
				k.toLowerCase().includes(query.toLowerCase()) &&
				(filter === "crosscheck"
					? !!v.crosscheck
					: !filter || filter === v.status),
		)
		.sort(
			([k, a], [j, b]) =>
				(filter === "crosscheck"
					? (b.crosscheck ?? 0) - (a.crosscheck ?? 0)
					: (b.loss ?? -1) - (a.loss ?? -1)) || k.localeCompare(j),
		);
	const change = (k: string) => {
		setId(k);
		const url = new URL(location.href);
		url.searchParams.set("case", k);
		window.history.replaceState(null, "", url);
	};
	const test = queue.evaluation.test;
	return (
		<div className="forest">
			<header className="masthead">
				<span className="brand">
					<Trees />
					Demeter
				</span>
				<strong>Forest loss review</strong>
				<span>Research · Brazil</span>
			</header>
			<main>
				<aside>
					<h2>{rows.length} sites</h2>
					<small>
						{filter === "crosscheck"
							? "Ordered by overlapping alert pixels"
							: "Ordered by flagged area"}
					</small>
					<input
						type="search"
						aria-label="Search sites"
						placeholder="Search site ID"
						value={query}
						onChange={(e) => setQuery(e.target.value)}
					/>
					<select
						aria-label="Filter queue"
						value={filter}
						onChange={(e) => setFilter(e.target.value)}
					>
						<option value="">All sites</option>
						<option value="crosscheck">
							External alerts outside flags (
							{Object.values(queue.sites).filter((s) => s.crosscheck).length})
						</option>
						{Object.entries(states).map(([k, v]) => (
							<option key={k} value={k}>
								{v}
							</option>
						))}
					</select>
					<nav>
						{rows.map(([k, m]) => (
							<button
								key={k}
								aria-pressed={k === id}
								type="button"
								onClick={() => change(k)}
							>
								<b>{k}</b>
								<span>{area(m.loss)}</span>
								<small>
									{states[m.status]}
									{m.crosscheck
										? " · " + count(m.crosscheck) + " px to check"
										: ""}
								</small>
							</button>
						))}
					</nav>
				</aside>
				<article>
					{Object.hasOwn(queue.sites, id) ? (
						<Inspection key={id} id={id} hash={queue.sites[id].sha256} />
					) : (
						<p>Choose a site.</p>
					)}
					<footer>
						Experimental detector · Two held-out regions ·{" "}
						{(test.precision * 100).toFixed(1)}% precision ·{" "}
						{(test.recall * 100).toFixed(1)}% recall against PRODES on eligible
						pixels. Missed clearings are common. A model flag cannot establish
						cause or legality.
					</footer>
				</article>
			</main>
		</div>
	);
}

function Inspection({ id, hash }: { id: string; hash: string }) {
	const [data, setData] = useState<Case>();
	const [layer, setLayer] = useState("loss");
	const [role, setRole] = useState(2);
	const [error, setError] = useState("");
	const [busy, setBusy] = useState(false);
	const [ready, setReady] = useState("");
	const [loaded, setLoaded] = useState("");
	const base = "/forest/" + encodeURIComponent(id);
	useEffect(() => {
		const ctl = new AbortController();
		fetch(base, { signal: ctl.signal, cache: "no-store" })
			.then((r) => r.json())
			.then((d) => {
				if (d.evidence !== hash || d.report.site !== id) throw Error();
				setData(d);
				setLayer(
					d.report.metrics.loss === 0 && d.report.layers.crosscheck
						? "crosscheck"
						: d.report.layers.loss
							? "loss"
							: "forest",
				);
			})
			.catch(() => {
				if (!ctl.signal.aborted)
					setError("Evidence mismatch. Reload the desk.");
			});
		return () => ctl.abort();
	}, [id, base, hash]);
	async function save(e: FormEvent<HTMLFormElement>) {
		e.preventDefault();
		if (!data || busy) return;
		const form = e.currentTarget;
		setBusy(true);
		try {
			const res = await fetch(base + "/decisions", {
				method: "POST",
				headers: { "Content-Type": "application/json" },
				body: JSON.stringify({
					...Object.fromEntries(new FormData(form)),
					evidence: hash,
					expected_last_decision_id: data.history.at(-1)?.id ?? 0,
				}),
			});
			if (!res.ok) throw Error();
			setData(await res.json());
			form.reset();
		} catch {
			setError("Save unconfirmed. Reload to verify history before retrying.");
		} finally {
			setBusy(false);
		}
	}
	if (error) return <p role="alert">{error}</p>;
	if (!data) return <p>Checking evidence…</p>;
	const { report: r, history } = data;
	const { metrics: m, context: c } = r;
	const f = r.frames[role];
	const src = base + "/image/" + f.role + "-" + f.acquired + ".png";
	const failed = () => setError("Image unavailable or changed. Review paused.");
	return (
		<>
			<h1>{id}</h1>
			<p>
				{states[m.status]} · {r.split} · A through C
			</p>
			<div className="fm">
				<div>
					Flagged area<b>{area(m.loss)}</b>
				</div>
				<div>
					Eligible forest<b>{area(m.baseline)}</b>
				</div>
				<div>
					Scored forest
					<b>
						{count(m.usable)} / {count(m.baseline)} px
					</b>
				</div>
			</div>
			{!!m.crosscheck && (
				<section className="cross-note">
					<strong>Check {count(m.crosscheck)} additional pixels</strong>
					<p>
						At least two of{" "}
						{["DETER", c.glad && "GLAD", c.radd && "RADD"]
							.filter(Boolean)
							.join(", ")}{" "}
						overlap here between A and C. These pixels were scored and left
						unflagged. The observations may be from different dates. The flagged
						area above stays unchanged.
					</p>
					<button type="button" onClick={() => setLayer("crosscheck")}>
						Show overlap in cyan
					</button>
				</section>
			)}
			{m.loss === 0 && (
				<p>
					No eligible pixels were flagged. Keep this case open for human review.
				</p>
			)}
			{m.loss === null && (
				<p>
					{m.baseline === 0
						? "No pixels met the baseline forest criteria. Review the original images and alerts."
						: "Less than 70% of eligible forest was visible across all dates. A clearer observation is needed."}
				</p>
			)}
			<div className="fgrid">
				<div>
					<div className="fdates">
						{r.frames.map((v, i) => (
							<button
								type="button"
								key={v.role}
								aria-pressed={role === i}
								onClick={() => setRole(i)}
							>
								{v.role} · {v.acquired}
							</button>
						))}
					</div>
					<div className="fphoto">
						<img
							key={src}
							src={src}
							alt={"Sentinel-2 " + f.role}
							onLoad={() => setReady(src)}
							onError={failed}
						/>
						{layer && (
							<img
								key={layer}
								src={base + "/image/" + layer}
								alt={labels[layer]}
								onLoad={() => setLoaded(layer)}
								onError={failed}
							/>
						)}
					</div>
					<small>
						Contains modified Copernicus Sentinel data · {f.stac_id}
					</small>
					<p>
						Switch the background date to inspect the same overlay. Index and
						radar declines compare A with C. Brighter colours indicate larger
						declines.
					</p>
				</div>
				<div>
					<h2>Evidence layers</h2>
					<select
						aria-label="Evidence layer"
						value={layer}
						onChange={(e) => setLayer(e.target.value)}
					>
						<option value="">Original imagery</option>
						{Object.keys(r.layers).map((k) => (
							<option key={k} value={k}>
								{labels[k]}
							</option>
						))}
					</select>
					<p>
						Mean NDVI decline · {m.mean_ndvi_drop ?? "Unknown"}
						<br />
						Mean NBR decline · {m.mean_nbr_drop ?? "Unknown"}
					</p>
					<p>
						VIIRS detections · {c.fire?.length ?? "Unavailable"}
						<br />
						MODIS detections · {c.modis?.length ?? "Unavailable"}
						{!!c.modis_missing?.length && (
							<span>
								{" "}
								(incomplete coverage for {c.modis_missing.join(", ")})
							</span>
						)}
						<br />
						DETER records · {c.alerts.records.length}
					</p>
					<p>
						GLAD · {c.glad?.dates.length ?? "Unknown"} detection dates
						<br />
						RADD · {c.radd?.dates.length ?? "Unknown"} detection dates
					</p>
					<p>
						Conservation units · {area(c.protected.pixels)}
						<br />
						Indigenous lands · {area(c.indigenous.pixels)}
					</p>
					<details>
						<summary>Dates and records</summary>
						{c.clear_pixels && (
							<p>
								Usable optical pixels ·{" "}
								{Object.entries(c.clear_pixels)
									.map(([key, n]) => key + " " + n)
									.join(" · ")}
							</p>
						)}
						{[c.fire, c.modis].map((events, i) =>
							events?.length ? (
								<p key={i ? "modis" : "viirs"}>
									{i ? "MODIS" : "VIIRS"} dates ·{" "}
									{[...new Set(events.map((e) => e.properties.acquired))]
										.sort()
										.join(", ")}
								</p>
							) : null,
						)}
						{[c.glad, c.radd].map(
							(feed, i) =>
								feed && (
									<p key={feed.version + (i ? "radar" : "optical")}>
										{i ? "WUR RADD" : "UMD GLAD"} · {feed.version} ·{" "}
										{feed.pixels} mapped pixels ·{" "}
										{feed.dates.join(", ") || "No dates in this snapshot"}
									</p>
								),
						)}
						{c.radar && (
							<p>
								Sentinel-1 orbit {c.radar.orbit.join(" ")} ·{" "}
								{c.radar.frames.map((v) => v.acquired.slice(0, 10)).join(", ")}.
								Radar is supporting evidence only.{" "}
								{c.radar.usable != null && (
									<>
										Comparable pixels · {c.radar.usable}. Terrain exclusions ·{" "}
										{c.radar.terrain_excluded}. Steep slopes are screened.
										Layover may remain.
									</>
								)}
							</p>
						)}
						{[
							...c.alerts.records,
							...c.protected.records,
							...c.indigenous.records,
						].map((v) => (
							<p key={v.id + v.name}>
								{v.name} · {v.id} {v.date}
							</p>
						))}
						<p>
							INPE TerraBrasilis · UMD Hansen GFC · NASA VIIRS via GFW · NASA
							FIRMS MODIS. Gaps in observations cannot rule out a fire.
						</p>
					</details>
				</div>
			</div>
			<form onSubmit={save}>
				<input
					name="reviewer"
					placeholder="Reviewer"
					aria-label="Reviewer"
					required
				/>
				<select name="action" aria-label="Action" defaultValue="" required>
					<option disabled value="">
						Decision
					</option>
					{Object.entries(actions).map(([k, v]) => (
						<option value={k} key={k}>
							{v}
						</option>
					))}
				</select>
				<textarea
					name="reason"
					aria-label="Reason"
					placeholder="Evidence and rationale"
					required
				/>
				<button
					type="submit"
					disabled={busy || ready !== src || (!!layer && loaded !== layer)}
				>
					Save decision
				</button>
			</form>
			<div className="fexports">
				<a
					download={id + "-forest.json"}
					href={
						"data:application/json;charset=utf-8," +
						encodeURIComponent(
							JSON.stringify(
								{
									...data,
									model_sha256: r.model_sha256,
									exclusions: {
										unobserved_forest_px: m.baseline - m.usable,
										radar_terrain_excluded: c.radar?.terrain_excluded ?? null,
										modis_missing: c.modis_missing ?? [],
									},
									uncertainty:
										"Uncalibrated experimental detector; missed clearings are common and flags do not establish cause or legality.",
								},
								null,
								2,
							),
						)
					}
				>
					Download evidence and history (JSON)
				</a>
				<a
					download={id + "-forest.html"}
					href={
						"data:text/html;charset=utf-8," +
						encodeURIComponent(buildForestHtml(id, data))
					}
				>
					Download auditable HTML report
				</a>
				<button type="button" onClick={() => window.print()}>
					Print report
				</button>
			</div>
			<details className="ffdbk">
				<summary>Reviewer feedback (separate from training labels)</summary>
				<p>
					Corrections recorded here are flagged <code>not_training_label=true</code> and never merged into model training labels.
				</p>
				<form
					onSubmit={async (e) => {
						e.preventDefault();
						if (!data || busy) return;
						const form = e.currentTarget;
						setBusy(true);
						try {
							const res = await fetch(base + "/feedback", {
								method: "POST",
								headers: { "Content-Type": "application/json" },
								body: JSON.stringify({
									...Object.fromEntries(new FormData(form)),
									evidence: hash,
								}),
							});
							if (!res.ok) throw Error();
							setData(await res.json());
							form.reset();
						} catch {
							setError("Feedback save unconfirmed. Reload to check.");
						} finally {
							setBusy(false);
						}
					}}
				>
					<input name="reviewer" placeholder="Feedback reviewer" aria-label="Feedback reviewer" required />
					<select name="classification" aria-label="Feedback classification" defaultValue="" required>
						<option disabled value="">Observed class</option>
						<option value="confirmed_forest_loss">Confirmed forest loss</option>
						<option value="seasonal_crops">Seasonal crops</option>
						<option value="burn_or_fire">Burn or fire</option>
						<option value="regrowth">Regrowth</option>
						<option value="cloud_or_shadow_artifact">Cloud or shadow artifact</option>
						<option value="uncertain">Uncertain</option>
					</select>
					<textarea name="notes" aria-label="Feedback notes" placeholder="Notes (optional)" />
					<button type="submit" disabled={busy}>Save feedback (non-training)</button>
				</form>
				{(data.feedback ?? []).map((fb) => (
					<p key={fb.id}>
						<b>{fb.classification} · {fb.reviewer}</b> · {fb.recorded} · Not a training label
						{fb.notes ? <><br />{fb.notes}</> : null}
					</p>
				))}
			</details>
			<h2>Review history</h2>
			{history.map((v) => (
				<p key={v.id}>
					<b>
						{actions[v.action]} · {v.reviewer}
					</b>{" "}
					· {v.recorded}
					<br />
					{v.reason} {v.notes} ·{" "}
					<a href={base + "/evidence/" + v.hash}>Evidence</a>
				</p>
			))}
		</>
	);
}
