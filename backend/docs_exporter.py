"""OpenAPI specification extractor, Markdown reference generator, and doc drift verifier."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from .app import create_app
from .schema_freeze import (
    API_CONTRACT_VERSION,
    FROZEN_API_ROUTES,
    compute_openapi_digest,
    verify_frozen_api_contract,
)

BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_OPENAPI_DOC = BACKEND_DIR / "OPENAPI_REFERENCE.md"
FRONTEND_DIST_DIR = BACKEND_DIR.parent / "frontend" / "dist"


@dataclass(frozen=True)
class OpenApiAuditResult:
    """Completeness and drift audit for OpenAPI metadata and frozen routes."""

    contract_version: str
    openapi_sha256: str
    total_routes: int
    documented_routes: int
    missing_descriptions: tuple[str, ...]
    schema_count: int
    doc_synced: bool


def extract_openapi_spec() -> dict:
    """Build the FastAPI application in memory and return its OpenAPI 3.1 schema."""
    app = create_app(seed_on_startup=False)
    verify_frozen_api_contract(app)
    return app.openapi()


def audit_openapi_metadata(reference_doc: Path | None = DEFAULT_OPENAPI_DOC) -> OpenApiAuditResult:
    """Verify every frozen API route carries OpenAPI summary/tags and optional Markdown sync."""
    app = create_app(seed_on_startup=False)
    verify_frozen_api_contract(app)
    spec = app.openapi()
    digest = compute_openapi_digest(app)
    paths = spec.get("paths", {})
    schemas = spec.get("components", {}).get("schemas", {})

    missing: list[str] = []
    documented = 0
    for route, methods in FROZEN_API_ROUTES.items():
        path_obj = paths.get(route, {})
        for method in methods:
            op = path_obj.get(method.lower(), {})
            if op.get("summary") and op.get("tags"):
                documented += 1
            else:
                missing.append(f"{method} {route}")

    rendered = render_openapi_markdown(spec, openapi_sha256=digest)
    doc_synced = False
    if reference_doc is not None and reference_doc.is_file():
        doc_synced = reference_doc.read_text(encoding="utf-8") == rendered

    return OpenApiAuditResult(
        contract_version=API_CONTRACT_VERSION,
        openapi_sha256=digest,
        total_routes=sum(len(m) for m in FROZEN_API_ROUTES.values()),
        documented_routes=documented,
        missing_descriptions=tuple(missing),
        schema_count=len(schemas),
        doc_synced=doc_synced,
    )


def render_openapi_markdown(spec: dict, *, openapi_sha256: str) -> str:
    """Render a deterministic Markdown reference from the live OpenAPI schema."""
    info = spec.get("info", {})
    paths = spec.get("paths", {})
    schemas = spec.get("components", {}).get("schemas", {})
    tags = spec.get("tags", [])

    lines = [
        f"# {info.get('title', 'Demeter API')} — OpenAPI Reference",
        "",
        f"- **Contract Version:** `{info.get('version', API_CONTRACT_VERSION)}`",
        f"- **OpenAPI SHA-256:** `{openapi_sha256}`",
        f"- **Frozen Endpoints:** `{len(FROZEN_API_ROUTES)}`",
        f"- **Component Schemas:** `{len(schemas)}`",
        "",
        f"{info.get('description', '').strip()}",
        "",
        "## API Tag Groups",
        "",
        "| Tag | Scope |",
        "| --- | --- |",
    ]
    for tag in tags:
        lines.append(f"| `{tag.get('name', '')}` | {tag.get('description', '')} |")

    lines.extend(
        [
            "",
            "## Endpoints",
            "",
            "| Method | Path | Tags | Summary | Status Codes |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for route in sorted(paths.keys()):
        path_item = paths[route]
        for method in sorted(path_item.keys()):
            if method.lower() not in {"get", "post", "put", "patch", "delete"}:
                continue
            op = path_item[method]
            op_tags = ", ".join(f"`{t}`" for t in op.get("tags", []))
            summary = str(op.get("summary", "")).replace("|", "\\|")
            codes = ", ".join(sorted(op.get("responses", {}).keys()))
            lines.append(f"| `{method.upper()}` | `{route}` | {op_tags} | {summary} | {codes} |")

    lines.extend(
        [
            "",
            "## Standard Error Envelope (`400`, `404`, `409`, `422`, `500`)",
            "",
            "All API errors emit a uniform JSON structure (`status`, `error_code`, `message`, `detail`, `path`, `errors`) defined in [error_handlers.py](error_handlers.py).",
            "",
        ]
    )
    return "\n".join(lines)


def export_backend_docs(
    output_dir: Path | str,
    *,
    markdown_reference: Path | None = None,
) -> dict[str, Path]:
    """Write canonical openapi.json and OPENAPI_REFERENCE.md outside frontend/dist."""
    resolved_out = Path(output_dir).resolve()
    resolved_dist = FRONTEND_DIST_DIR.resolve()
    if resolved_out == resolved_dist or resolved_dist in resolved_out.parents:
        raise ValueError("Generated API docs cannot be placed inside frontend/dist")
    resolved_out.mkdir(parents=True, exist_ok=True)

    app = create_app(seed_on_startup=False)
    verify_frozen_api_contract(app)
    spec = app.openapi()
    digest = compute_openapi_digest(app)
    md_text = render_openapi_markdown(spec, openapi_sha256=digest)

    json_path = resolved_out / "openapi.json"
    md_path = resolved_out / "OPENAPI_REFERENCE.md"
    json_path.write_bytes((json.dumps(spec, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    md_path.write_bytes(md_text.encode("utf-8"))
    if markdown_reference is not None:
        markdown_reference.write_bytes(md_text.encode("utf-8"))
    return {"openapi_json": json_path, "openapi_markdown": md_path}


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to export OpenAPI docs or verify docs alignment."""
    parser = argparse.ArgumentParser(description="Verify or export Demeter OpenAPI documentation")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Write openapi.json and OPENAPI_REFERENCE.md into this directory",
    )
    parser.add_argument(
        "--write-reference",
        action="store_true",
        help="Regenerate backend/OPENAPI_REFERENCE.md in place",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Fail unless all frozen routes have metadata and backend/OPENAPI_REFERENCE.md is synced",
    )
    args = parser.parse_args(argv)

    spec = extract_openapi_spec()
    app = create_app(seed_on_startup=False)
    digest = compute_openapi_digest(app)

    if args.write_reference:
        DEFAULT_OPENAPI_DOC.write_bytes(
            render_openapi_markdown(spec, openapi_sha256=digest).encode("utf-8")
        )

    if args.output_dir is not None:
        export_backend_docs(args.output_dir)

    audit = audit_openapi_metadata(DEFAULT_OPENAPI_DOC if args.verify else None)
    print(
        json.dumps(
            {
                "contract_version": audit.contract_version,
                "openapi_sha256": audit.openapi_sha256,
                "total_routes": audit.total_routes,
                "documented_routes": audit.documented_routes,
                "missing_descriptions": list(audit.missing_descriptions),
                "schema_count": audit.schema_count,
                "doc_synced": audit.doc_synced,
            },
            indent=2,
        )
    )
    if args.verify and (audit.missing_descriptions or not audit.doc_synced):
        return 1
    return 0 if not audit.missing_descriptions else 1


if __name__ == "__main__":
    raise SystemExit(main())
