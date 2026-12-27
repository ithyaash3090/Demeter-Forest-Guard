// The trusted training artifact stays outside public/. Only verified masks reach the app.
import { existsSync, readFileSync, readdirSync, unlinkSync, writeFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { join } from "node:path";

const root = fileURLToPath(new URL("../", import.meta.url));
const dist = join(root, "frontend", "dist");
const evidence = join(dist, "evidence");
const checkpoint = process.env.DEMETER_CHECKPOINT || join(root, "build", "ml_benchmark", "siamese_p3t4.pt");
const manifest = join(evidence, "model-results.json");
const release = JSON.parse(readFileSync(join(root, "ml/forest_change_v1.json"), "utf8"));
const original = release.models.siamese_unet_resnet34;
const hasWeights = existsSync(checkpoint);
if (!hasWeights && process.env.DEMETER_CHECKPOINT) throw new Error("DEMETER_CHECKPOINT does not exist");
if (hasWeights) {
  const env = join(root, "build", "model-env", process.platform === "win32" ? "Scripts/python.exe" : "bin/python");
  const python = process.env.DEMETER_PYTHON || (existsSync(env) ? env : "python");
  const result = spawnSync(python, ["-m", "scripts.predict_sites", "--checkpoint", checkpoint, "--output", evidence,
    "--datasets", process.env.DEMETER_DATASETS || "datasets"],
    { cwd: root, stdio: "inherit" });
  if (result.error || result.status !== 0) throw result.error ?? new Error("Original checkpoint inference failed");
}
// Vite may have copied old experiment outputs into this generated directory.
const run = hasWeights && existsSync(manifest) && JSON.parse(readFileSync(manifest, "utf8"));
const verified = run && run.model === original.model_version && run.model_sha256 === original.checkpoint_sha256;
if (hasWeights && !verified) throw new Error("Original model did not produce a matching run");
if (!verified && existsSync(evidence)) {
  if (existsSync(manifest)) unlinkSync(manifest);
  for (const entry of readdirSync(evidence, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    for (const name of ["model-B.png", "model-C.png", "model-heat-B.png", "model-heat-C.png"]) {
      const file = join(evidence, entry.name, name);
      if (existsSync(file)) unlinkSync(file);
    }
  }
  console.log("Original Siamese U-Net unavailable. Serving measured RGB layers and saved test metrics.");
}
const index = join(dist, "index.html");
const meta = `<meta name="demeter-inference" content="${verified ? "siamese-v1" : "none"}">`;
writeFileSync(index, readFileSync(index, "utf8").replace("</head>", meta + "</head>"));
