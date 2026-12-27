// Run inside the Vercel build, never on a page view or a function cold start.
import { readFileSync, writeFileSync } from "node:fs";

const path = "public/index.html";
const revision = process.argv[2];
if (!/^[a-f0-9]{12}$/.test(revision)) throw new Error("Expected a Git revision");
const environment = process.env.VERCEL_ENV === "production" ? "Production" : "Preview";
const html = readFileSync(path, "utf8");
if (!html.includes("</head>") || html.includes('name="demeter-deployment"')) {
  throw new Error("Expected a fresh production index");
}
const meta = `<meta name="demeter-deployment" content="${new Date().toISOString()}" data-revision="${revision}" data-environment="${environment}">`;
writeFileSync(path, html.replace("</head>", `  ${meta}\n  </head>`));
