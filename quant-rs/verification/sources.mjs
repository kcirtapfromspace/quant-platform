// Capture workspace inputs independently of Cargo's cache or Git status.
// Digests establish which checkout was present, not the scope of the proofs.
import { createHash } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import { fileURLToPath } from "node:url";

process.chdir(fileURLToPath(new URL("..", import.meta.url)));
function* files(dir) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    if (["target", "__pycache__", ".git"].includes(entry.name)) continue;
    const path = dir + "/" + entry.name;
    if (entry.isDirectory()) yield* files(path);
    else if (entry.isFile() && !entry.name.startsWith(".")) yield path;
  }
}

const inputs = ["Cargo.lock", "Cargo.toml", "rust-toolchain.toml"];
for (const name of readdirSync(".")) {
  if (!name.startsWith("quant-")) continue;
  for (const path of files(name)) {
    if (path.endsWith(".rs") || path.endsWith("/Cargo.toml")) inputs.push(path);
  }
}
for (const path of files("verification")) {
  if (/\.(mjs|sh|cfg|tla|tsv|py|txt|rs|toml|lock|yaml|dockerignore)$/.test(path)
      || path.endsWith("/Dockerfile")) inputs.push(path);
}
for (const path of inputs.sort()) {
  const hash = createHash("sha256").update(readFileSync(path)).digest("hex");
  console.log(hash + "  " + path);
}
