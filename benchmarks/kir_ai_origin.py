from __future__ import annotations

import argparse
import io
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


logger = logging.getLogger(__name__)


MARKER_FILE = ".kir-ai-origin.json"


@dataclass(frozen=True)
class ExportedOrigin:
    source_repo: Path
    workspace: Path
    revision: str
    commit: str
    marker: dict[str, Any]


def materialize_origin_main(
    *,
    source_repo: Path,
    workspace: Path,
    revision: str = "origin/main",
) -> ExportedOrigin:
    source = source_repo.expanduser().resolve()
    target = workspace.expanduser().resolve()
    commit = _git_stdout(source, "rev-parse", "--verify", f"{revision}^{{commit}}").strip()
    marker = {
        "source_repo": str(source),
        "revision": revision,
        "commit": commit,
    }

    if _workspace_matches(target, marker):
        return ExportedOrigin(source_repo=source, workspace=target, revision=revision, commit=commit, marker=marker)

    _replace_workspace_from_git_archive(source=source, target=target, commit=commit)
    marker_payload = {
        **marker,
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }
    (target / MARKER_FILE).write_text(json.dumps(marker_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return ExportedOrigin(
        source_repo=source,
        workspace=target,
        revision=revision,
        commit=commit,
        marker=marker_payload,
    )


def cargo_cache_environment(*, source_repo: Path, env: Mapping[str, str] | None = None) -> dict[str, str]:
    result = dict(env or {})
    host_home = _host_home_from_source(source_repo)
    if host_home is None:
        return result
    cargo_home = host_home / ".cargo"
    rustup_home = host_home / ".rustup"
    if not result.get("CARGO_HOME") and cargo_home.exists():
        result["CARGO_HOME"] = str(cargo_home)
    if not result.get("RUSTUP_HOME") and rustup_home.exists():
        result["RUSTUP_HOME"] = str(rustup_home)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run kir-ai from an origin/main source export.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    serve = subparsers.add_parser("serve")
    serve.add_argument("--source-repo", type=Path, default=Path("../kir-ai"))
    serve.add_argument("--workspace", type=Path, default=Path(".cache/kir-ai/origin-main"))
    serve.add_argument("--revision", default="origin/main")
    serve.add_argument("--addr", default="127.0.0.1:8021")
    serve.add_argument("--cargo", default="cargo")
    serve.add_argument("--release", action="store_true")
    serve.add_argument("--deterministic-test-backend", action="store_true")
    serve.add_argument("--snapshot", type=Path)
    serve.add_argument("--hf-snapshot")
    serve.add_argument("--hf-revision")
    serve.add_argument("--loader")
    serve.add_argument("--family")
    serve.add_argument("--model-id", default="local-qwen36")
    serve.add_argument("--max-new-tokens", type=int)
    serve.add_argument("--max-prefill-tokens", type=int)
    serve.add_argument("--mlx-endpoint")
    serve.add_argument("--start-mlx-server", action="store_true")
    serve.add_argument("--mlx-server", default="mlx_lm.server")
    serve.add_argument("--mlx-host")
    serve.add_argument("--mlx-port", type=int)
    serve.add_argument("--mlx-startup-timeout-seconds", type=int, default=180)
    serve.add_argument("--mlx-chat-template-args", default='{"enable_thinking":false}')
    serve.add_argument("--mlx-max-tokens", type=int, default=256)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    if args.command == "serve":
        return _serve(args)
    raise AssertionError(f"unhandled command: {args.command}")


def _serve(args: argparse.Namespace) -> int:
    exported = materialize_origin_main(
        source_repo=args.source_repo,
        workspace=args.workspace,
        revision=args.revision,
    )
    logger.info(
        json.dumps(
            {
                "event": "kir_ai_origin_main_exported",
                "source_repo": str(exported.source_repo),
                "workspace": str(exported.workspace),
                "revision": exported.revision,
                "commit": exported.commit,
            },
            sort_keys=True,
        )
    )
    local_env = dict(os.environ)
    local_env.update(cargo_cache_environment(source_repo=exported.source_repo, env=local_env))

    snapshot = args.snapshot
    if args.hf_snapshot:
        snapshot = _resolve_hf_snapshot(
            repo_id=args.hf_snapshot,
            revision=args.hf_revision,
            env=local_env,
        )
    mlx_endpoint = args.mlx_endpoint
    sidecar: subprocess.Popen[str] | None = None
    if args.start_mlx_server:
        if snapshot is None:
            raise ValueError("--start-mlx-server requires --snapshot or --hf-snapshot")
        bind_host = args.mlx_host or _host_from_addr(args.addr)
        endpoint_host = "127.0.0.1" if bind_host in {"0.0.0.0", "::"} else bind_host
        mlx_port = args.mlx_port or _find_free_port(bind_host)
        mlx_endpoint = mlx_endpoint or f"http://{endpoint_host}:{mlx_port}/v1"
        sidecar_command = _mlx_server_command(
            server=_resolve_executable(args.mlx_server, source_repo=exported.source_repo),
            snapshot=snapshot,
            host=bind_host,
            port=mlx_port,
            chat_template_args=args.mlx_chat_template_args,
            max_tokens=args.mlx_max_tokens,
        )
        logger.info(
            json.dumps(
                {
                    "event": "kir_ai_mlx_sidecar_starting",
                    "command": sidecar_command,
                    "endpoint": mlx_endpoint,
                },
                sort_keys=True,
            )
        )
        sidecar = subprocess.Popen(sidecar_command, text=True)
        ready = _wait_for_http(
            f"{mlx_endpoint.rstrip('/')}/models",
            timeout_seconds=args.mlx_startup_timeout_seconds,
            stop_when=lambda: sidecar is not None and sidecar.poll() is not None,
        )
        if not ready["ok"]:
            _terminate_process(sidecar)
            logger.info(
                json.dumps(
                    {
                        "event": "kir_ai_mlx_sidecar_failed",
                        "endpoint": mlx_endpoint,
                        "detail": ready,
                    },
                    sort_keys=True,
                )
            )
            return 1

    command = [args.cargo, "run"]
    if args.release:
        command.append("--release")
    command.extend(["-p", "llm-engine", "--", "serve", "--addr", args.addr])
    if snapshot is not None:
        command.extend(["--snapshot", str(snapshot), "--model-id", args.model_id])
    if args.loader:
        command.extend(["--loader", args.loader])
    if args.family:
        command.extend(["--family", args.family])
    if mlx_endpoint:
        command.extend(["--mlx-endpoint", mlx_endpoint])
    if args.max_new_tokens is not None:
        command.extend(["--max-new-tokens", str(args.max_new_tokens)])
    if args.max_prefill_tokens is not None:
        command.extend(["--max-prefill-tokens", str(args.max_prefill_tokens)])
    if args.deterministic_test_backend:
        command.append("--deterministic-test-backend")

    if sidecar is not None:
        return _run_kir_with_sidecar(command=command, workspace=exported.workspace, sidecar=sidecar)

    resolved_cargo = shutil.which(args.cargo)
    if resolved_cargo is None:
        logger.error("--cargo '%s' not found on PATH", args.cargo)
        return 1
    os.chdir(exported.workspace)
    os.execvp(resolved_cargo, command)
    return 127


def _workspace_matches(workspace: Path, marker: dict[str, str]) -> bool:
    marker_path = workspace / MARKER_FILE
    cargo_toml = workspace / "Cargo.toml"
    if not marker_path.is_file() or not cargo_toml.is_file():
        return False
    try:
        existing = json.loads(marker_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return all(existing.get(key) == value for key, value in marker.items())


def _host_home_from_source(source_repo: Path) -> Path | None:
    source = source_repo.expanduser().resolve()
    if source.parent.name == "source":
        return source.parent.parent
    for parent in source.parents:
        if parent.name == "source":
            return parent.parent
    return None


def _replace_workspace_from_git_archive(*, source: Path, target: Path, commit: str) -> None:
    _remove_existing_workspace(target)
    target.mkdir(parents=True, exist_ok=True)
    archive = subprocess.check_output(["git", "-C", str(source), "archive", "--format=tar", commit])
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        _safe_extract_all(tar, target)


def _remove_existing_workspace(target: Path) -> None:
    if not target.exists():
        return
    resolved = target.resolve()
    if resolved == Path(resolved.anchor) or resolved == resolved.home() or len(resolved.parts) < 4:
        raise ValueError(f"refusing to remove unsafe kir-ai export workspace: {resolved}")
    if target.is_dir() and not target.is_symlink():
        shutil.rmtree(target)
    else:
        target.unlink()


def _safe_extract_all(archive: tarfile.TarFile, target: Path) -> None:
    root = target.resolve()
    for member in archive.getmembers():
        member_path = Path(member.name)
        if member_path.is_absolute() or ".." in member_path.parts:
            raise ValueError(f"unsafe path in git archive: {member.name}")
        destination = (root / member.name).resolve()
        if not destination.is_relative_to(root):
            raise ValueError(f"archive member escapes workspace: {member.name}")
        archive.extract(member, root, filter="data")


def _resolve_hf_snapshot(*, repo_id: str, revision: str | None, env: Mapping[str, str]) -> Path:
    repo_dir = _hf_hub_cache(env) / ("models--" + repo_id.replace("/", "--"))
    snapshots_dir = repo_dir / "snapshots"
    resolved_revision = revision
    if resolved_revision is None:
        main_ref = repo_dir / "refs" / "main"
        if main_ref.is_file():
            resolved_revision = main_ref.read_text(encoding="utf-8").strip()
    elif (repo_dir / "refs" / resolved_revision).is_file():
        resolved_revision = (repo_dir / "refs" / resolved_revision).read_text(encoding="utf-8").strip()

    if resolved_revision:
        candidate = snapshots_dir / resolved_revision
        if candidate.is_dir():
            return candidate
        raise FileNotFoundError(f"missing cached HF snapshot {repo_id}@{resolved_revision}: {candidate}")

    candidates = [path for path in snapshots_dir.iterdir() if path.is_dir()] if snapshots_dir.is_dir() else []
    if not candidates:
        raise FileNotFoundError(f"no cached HF snapshots found for {repo_id} under {snapshots_dir}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _hf_hub_cache(env: Mapping[str, str]) -> Path:
    if env.get("HF_HUB_CACHE"):
        return Path(env["HF_HUB_CACHE"]).expanduser().resolve()
    if env.get("HF_HOME"):
        return (Path(env["HF_HOME"]).expanduser() / "hub").resolve()
    return (Path.home() / ".cache" / "huggingface" / "hub").resolve()


def _mlx_server_command(
    *,
    server: str,
    snapshot: Path,
    host: str,
    port: int,
    chat_template_args: str | None,
    max_tokens: int | None,
) -> list[str]:
    command = [
        server,
        "--model",
        str(snapshot),
        "--host",
        host,
        "--port",
        str(port),
    ]
    if chat_template_args:
        command.extend(["--chat-template-args", chat_template_args])
    if max_tokens is not None:
        command.extend(["--max-tokens", str(max_tokens)])
    return command


def _resolve_executable(executable: str, *, source_repo: Path) -> str:
    if "/" in executable:
        return executable
    resolved = shutil.which(executable)
    if resolved:
        return resolved
    host_home = _host_home_from_source(source_repo)
    if host_home is None:
        return executable
    candidates = [
        host_home / ".local" / "bin" / executable,
        host_home / ".local" / "share" / "mise" / "shims" / executable,
    ]
    mise_installs = host_home / ".local" / "share" / "mise" / "installs" / "python"
    if mise_installs.is_dir():
        candidates.extend(mise_installs.glob(f"*/bin/{executable}"))
    existing = [path for path in candidates if path.is_file() and os.access(path, os.X_OK)]
    if not existing:
        return executable
    return str(max(existing, key=lambda path: path.stat().st_mtime))


def _run_kir_with_sidecar(
    *,
    command: list[str],
    workspace: Path,
    sidecar: subprocess.Popen[str],
) -> int:
    kir = subprocess.Popen(command, cwd=workspace, text=True)
    try:
        return kir.wait()
    finally:
        _terminate_process(kir)
        _terminate_process(sidecar)


def _terminate_process(process: subprocess.Popen[str] | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=15)


def _wait_for_http(
    url: str,
    *,
    timeout_seconds: int,
    stop_when: Any = None,
) -> dict[str, Any]:
    started = time.monotonic()
    last_error = ""
    while time.monotonic() - started < timeout_seconds:
        if stop_when is not None and stop_when():
            return {"ok": False, "url": url, "error": last_error, "stopped": True}
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if 200 <= response.status < 300:
                    return {
                        "ok": True,
                        "url": url,
                        "status_code": response.status,
                        "elapsed_seconds": time.monotonic() - started,
                    }
        except Exception as exc:
            last_error = repr(exc)
        time.sleep(1)
    return {"ok": False, "url": url, "error": last_error, "stopped": False}


def _host_from_addr(addr: str) -> str:
    if addr.startswith("[") and "]" in addr:
        return addr[1:].split("]", 1)[0]
    if ":" in addr:
        return addr.rsplit(":", 1)[0] or "127.0.0.1"
    return "127.0.0.1"


def _find_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _git_stdout(cwd: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(cwd), *args], text=True)


if __name__ == "__main__":
    raise SystemExit(main())
