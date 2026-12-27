import "@fontsource-variable/inter";
import "leaflet/dist/leaflet.css";
import "./styles.css";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { ForestDesk } from "./ForestDesk";
import { App } from "./App";

const root = document.getElementById("root");
if (!root) throw new Error("Missing application root");

const deployment = document.querySelector<HTMLMetaElement>(
	'meta[name="demeter-deployment"]',
);
const inference = document.querySelector<HTMLMetaElement>(
	'meta[name="demeter-inference"]',
);
const model = deployment?.dataset.model ?? inference?.content;
createRoot(root).render(
	<StrictMode>
		{!deployment && new URLSearchParams(location.search).has("forest") ? (
			<ForestDesk />
		) : (
			<App practice={true} predictions={!model || model === "siamese-v1"} />
		)}
	</StrictMode>,
);
