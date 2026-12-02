"""Bind a ctx child image check to its numbered patches and installed hashes."""

import json

from apply_overlays import check_files

RECEIPT = "ctx-child-build.json"
OVERLAY_ALLOWLIST = {
    "vllm/v1/worker/gpu/cudagraph_utils.py",
    "vllm/v1/worker/gpu/model_runner.py",
}


def install_sources(root, sources):
    for rel, content in sources.items():
        path = root / rel
        path.write_bytes(content)
        for cached in path.parent.glob(f"__pycache__/{path.stem}.*.pyc"):
            cached.unlink()


def expected_receipt(variant):
    if variant not in ("bucket", "workspace", "combined"):
        raise ValueError("Unexpected ctx child variant")
    patches, files = [], {}
    if variant in ("bucket", "combined"):
        import build_ctx_bucket as bucket

        parent = bucket.R18B_IMAGE
        patches.append(bucket.PATCH.name)
        files.update(bucket.FILES)
    if variant in ("workspace", "combined"):
        import build_ctx_workspace as workspace

        parent = workspace.R18B_IMAGE
        patches.append(workspace.PATCH.name)
        if variant == "combined":
            from build_ctx_combined import workspace_pins

            files.update(workspace_pins())
        else:
            files.update(workspace.FILES)
    return dict(schema=1, variant=variant, parent_image=parent, patches=patches,
                files={path: {"after": after} for path, (_, after) in files.items()})


def write_receipt(kit, variant):
    (kit / RECEIPT).write_text(json.dumps(expected_receipt(variant), indent=2) + "\n")


def overlay_pins(kit, roots, files):
    receipt_path = kit / RECEIPT
    if not receipt_path.exists():
        return files
    receipt = json.loads(receipt_path.read_text())
    if receipt != expected_receipt(receipt["variant"]):
        raise ValueError("Ctx child build receipt differs from pinned sources")
    child_files = receipt["files"]
    check_files(roots, child_files, "after")
    overrides = child_files.keys() & files.keys()
    allowed = OVERLAY_ALLOWLIST if receipt["variant"] in ("bucket", "combined") else set()
    if overrides != allowed:
        raise ValueError("Ctx child changes outside the overlay SHA-256 allowlist")
    print(f"PASS ctx {receipt['variant']} child receipt and installed SHA-256 pins")
    return files | {path: child_files[path] for path in overrides}
