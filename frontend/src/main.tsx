import "@fontsource-variable/inter";
import "leaflet/dist/leaflet.css";
import "./styles.css";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";

const root = document.getElementById("root");
if (!root) throw new Error("Missing application root");

const deployment = document.querySelector<HTMLMetaElement>('meta[name="demeter-deployment"]');
createRoot(root).render(
  <StrictMode>
    <App practice={!deployment} predictions={!deployment || deployment.dataset.model === "siamese-v1"} />
  </StrictMode>,
);
