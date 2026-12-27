import "@fontsource-variable/inter";
import "leaflet/dist/leaflet.css";
import "./styles.css";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { VisitPage } from "./VisitPlanner";
import { App } from "./App";

const root = document.getElementById("root");
if (!root) throw new Error("Missing application root");

createRoot(root).render(
  <StrictMode>
    {new URLSearchParams(location.search).has("visits") ? <VisitPage /> : <App />}
  </StrictMode>,
);
