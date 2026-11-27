# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Loopback-only stdlib HTTP server backing the interactive Fusion Workbench."""

from __future__ import annotations

import base64
import binascii
import json
import socket
import sys
import tempfile
import threading
import webbrowser
from contextlib import suppress
from dataclasses import dataclass, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, cast

from vllm_torchtpu.megakernel.core import errors

from .calibrate import CalibrateOptions, calibrate_trace
from .chips import ChipSpec, resolve_chip_spec
from .constants import DEFAULT_CHIP, MAX_TRACE_BYTES, MEASUREMENTS_SCHEMA
from .models import MODEL_PRESETS, ModelProfile, resolve_model_profile
from .regimes import RegimeSweepOptions, advise_regimes
from .specs import (
    MeasurementsData,
    WorkloadSpec,
    as_mapping,
    load_measurements,
    workload_spec_from_mapping,
)
from .workbench import (
    PhaseMapOptions,
    build_phase_map_payload,
    evaluate_workbench_payload,
    render_workbench_html,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .specs import AdvisorSweepReport, ParallelismRecommendation

__all__ = [
    "DEFAULT_SERVE_HOST",
    "DEFAULT_SERVE_MODEL",
    "DEFAULT_SERVE_PORT",
    "LOOPBACK_HOSTS",
    "MAX_JSON_BODY_BYTES",
    "MAX_TCP_PORT",
    "MAX_TRACE_UPLOAD_BYTES",
    "MAX_TRACE_UPLOAD_JSON_BODY_BYTES",
    "WorkbenchServerOptions",
    "create_workbench_server",
    "run_workbench_server",
    "validate_loopback_host",
]

DEFAULT_SERVE_HOST = "127.0.0.1"
DEFAULT_SERVE_PORT = 8765
DEFAULT_SERVE_MODEL = "qwen3.5-397b"
MAX_TCP_PORT = 65535
LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
MAX_JSON_BODY_BYTES = 1 * 1024 * 1024
MAX_TRACE_UPLOAD_BYTES = MAX_TRACE_BYTES
MAX_TRACE_UPLOAD_JSON_BODY_BYTES = (MAX_TRACE_UPLOAD_BYTES * 4) // 3 + 65536
ALLOWED_UPLOAD_SUFFIXES: tuple[str, ...] = (".json", ".json.gz", ".xplane.pb")


@dataclass(frozen=True)
class WorkbenchServerOptions:
    """Configuration options for running the loopback workbench HTTP server."""

    host: str = DEFAULT_SERVE_HOST
    port: int = DEFAULT_SERVE_PORT
    measurements: str | Path | MeasurementsData | None = None
    open_browser: bool = False
    base_workload: WorkloadSpec | None = None


def validate_loopback_host(host: str) -> str:
    """Validate that `host` is a strict loopback address."""
    cleaned = host.strip()
    if cleaned not in LOOPBACK_HOSTS:
        msg = f"--host must be loopback ({sorted(LOOPBACK_HOSTS)}), got {host!r}"
        raise errors.MegakernelConfigError(msg)
    return cleaned


def _validate_upload_filename(raw_name: object) -> str:
    """Validate uploaded trace filename against path traversal and suffixes."""
    if type(raw_name) is not str or not raw_name.strip():
        msg = "Upload requires a non-empty filename"
        raise errors.MegakernelConfigError(msg)
    cleaned = raw_name.strip()
    if (
        "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or Path(cleaned).name != cleaned
    ):
        msg = f"Invalid upload filename: {raw_name!r}"
        raise errors.MegakernelConfigError(msg)
    if not cleaned.endswith(ALLOWED_UPLOAD_SUFFIXES):
        msg = (
            f"Unsupported upload extension {cleaned!r}; "
            f"expected {ALLOWED_UPLOAD_SUFFIXES}"
        )
        raise errors.MegakernelConfigError(msg)
    return cleaned


class _WorkbenchServerState:
    """Mutable session state held by the loopback workbench HTTP server."""

    def __init__(
        self,
        profile: ModelProfile,
        chip_spec: ChipSpec,
        *,
        measurements: MeasurementsData | None = None,
        base_workload: WorkloadSpec | None = None,
    ) -> None:
        """Initialize server state with model, chip, and optional calibration."""
        self.profile = profile
        self.chip_spec = chip_spec
        self._lock = threading.Lock()
        self.measurements = measurements
        self.base_workload = base_workload
        self.sweep = advise_regimes(
            profile,
            chip_spec,
            options=RegimeSweepOptions(
                measurements=measurements,
                base_workload=base_workload,
            ),
        )

    def snapshot(self) -> tuple[MeasurementsData | None, AdvisorSweepReport]:
        """Return a thread-safe `(measurements, sweep)` snapshot pair."""
        with self._lock:
            return self.measurements, self.sweep

    def update_measurements(self, measurements: MeasurementsData) -> None:
        """Replace active measurements and swap the refreshed sweep atomically."""
        updated_sweep = advise_regimes(
            self.profile,
            self.chip_spec,
            options=RegimeSweepOptions(
                measurements=measurements,
                base_workload=self.base_workload,
            ),
        )
        with self._lock:
            self.measurements = measurements
            self.sweep = updated_sweep


def _calibrate_uploaded_bytes(
    state: _WorkbenchServerState, filename: str, raw_bytes: bytes
) -> dict[str, object]:
    """Calibrate uploaded trace or measurements bytes in a temporary folder."""
    with tempfile.TemporaryDirectory(prefix="mka_wb_upload_") as tmp_dir:
        upload_path = Path(tmp_dir) / filename
        upload_path.write_bytes(raw_bytes)
        if filename.endswith(".json"):
            try:
                parsed_doc = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                msg = f"Invalid JSON upload {filename}: {exc}"
                raise errors.MegakernelConfigError(msg) from exc
            if (
                type(parsed_doc) is dict
                and parsed_doc.get("schema") == MEASUREMENTS_SCHEMA
            ):
                state.update_measurements(
                    load_measurements(upload_path, chip_name=state.chip_spec.name)
                )
                return dict(parsed_doc)
        out_json = Path(tmp_dir) / "calibrated.json"
        is_preset = state.profile.name in MODEL_PRESETS
        payload = calibrate_trace(
            upload_path,
            out_json,
            options=CalibrateOptions(
                chip=state.chip_spec.name,
                model=state.profile.name if is_preset else None,
                num_layers=None if is_preset else state.profile.num_layers,
            ),
        )
        state.update_measurements(
            load_measurements(out_json, chip_name=state.chip_spec.name)
        )
        return dict(payload)


def _merge_server_table_overrides(
    base_workload: WorkloadSpec | None,
    request_overrides: tuple[tuple[str, bool], ...] | None,
) -> tuple[tuple[str, bool], ...] | None:
    """Layer CLI host-table overrides beneath explicit JSON overrides."""
    base_overrides = (
        None if base_workload is None else base_workload.host_table_hbm_overrides
    )
    if request_overrides is None:
        return base_overrides
    if not request_overrides or not base_overrides:
        return request_overrides
    merged = dict(base_overrides)
    merged.update(request_overrides)
    return tuple(merged.items())


def _workload_with_server_defaults(
    body: Mapping[str, object],
    base_workload: WorkloadSpec | None,
    layout: ParallelismRecommendation,
) -> WorkloadSpec:
    """Inherit sweep layout defaults and CLI overrides before JSON overrides."""
    parsed = workload_spec_from_mapping(body)
    base_execution = None if base_workload is None else base_workload.execution
    kv_page_size = (
        parsed.kv_page_size
        if body.get("kv_page_size") is not None or base_workload is None
        else base_workload.kv_page_size
    )
    return replace(
        parsed,
        layout_execution=layout.execution,
        layout_host_table_hbm_overrides=layout.host_table_hbm_overrides,
        execution=parsed.execution if parsed.execution is not None else base_execution,
        host_table_hbm_overrides=_merge_server_table_overrides(
            base_workload, parsed.host_table_hbm_overrides
        ),
        kv_page_size=kv_page_size,
    )


def _default_layout_for_phase(
    active_sweep: AdvisorSweepReport, body: Mapping[str, object]
) -> ParallelismRecommendation:
    """Return the sweep default layout matching the requested serving phase."""
    raw_phase = body.get("phase")
    normalized_phase = raw_phase.strip().lower() if type(raw_phase) is str else None
    if normalized_phase == "prefill" and active_sweep.prefill_parallelism is not None:
        return active_sweep.prefill_parallelism
    return active_sweep.parallelism


def _dispatch_post_route(
    state: _WorkbenchServerState, route: str, body: Mapping[str, object]
) -> tuple[HTTPStatus, dict[str, object]]:
    """Route a decoded JSON POST payload to the matching Python advisor API."""
    if route == "/api/advise":
        active_measurements, active_sweep = state.snapshot()
        default_layout = _default_layout_for_phase(active_sweep, body)
        workload = _workload_with_server_defaults(
            body, state.base_workload, default_layout
        )
        return HTTPStatus.OK, evaluate_workbench_payload(
            state.profile,
            workload,
            state.chip_spec,
            measurements=active_measurements,
        )
    if route == "/api/phase_map":
        active_measurements, active_sweep = state.snapshot()
        default_layout = _default_layout_for_phase(active_sweep, body)
        workload = _workload_with_server_defaults(
            body, state.base_workload, default_layout
        )
        return HTTPStatus.OK, build_phase_map_payload(
            state.profile,
            state.chip_spec,
            active_sweep,
            options=PhaseMapOptions(
                phase=workload.phase,
                base_workload=workload,
                measurements=active_measurements,
            ),
        )
    if route == "/api/calibrate":
        filename = _validate_upload_filename(body.get("filename"))
        encoded = body.get("content_base64")
        if type(encoded) is not str:
            msg = "Upload requires string content_base64"
            raise errors.MegakernelConfigError(msg)
        try:
            raw_bytes = base64.b64decode(encoded, validate=True)
        except binascii.Error as exc:
            msg = f"Invalid base64 payload: {exc}"
            raise errors.MegakernelConfigError(msg) from exc
        if len(raw_bytes) > MAX_TRACE_UPLOAD_BYTES:
            return HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {
                "error": f"Decoded trace exceeds {MAX_TRACE_UPLOAD_BYTES} byte limit"
            }
        return HTTPStatus.OK, {
            "measurements": _calibrate_uploaded_bytes(state, filename, raw_bytes),
            "active": True,
        }
    return HTTPStatus.NOT_FOUND, {"error": "Unknown route"}


class _WorkbenchHTTPServer(ThreadingHTTPServer):
    """Loopback `ThreadingHTTPServer` holding typed workbench session state."""

    def __init__(
        self,
        server_address: tuple[str, int],
        state: _WorkbenchServerState,
    ) -> None:
        """Bind server socket and attach `state`."""
        self.workbench_state = state
        super().__init__(server_address, _WorkbenchHandler)
        requested_host = str(server_address[0])
        bound_host = str(self.server_address[0])
        bound_port = int(self.server_address[1])
        host_names = {requested_host, bound_host}
        self.allowed_authorities: frozenset[str] = frozenset(
            f"[{name}]:{bound_port}" if ":" in name else f"{name}:{bound_port}"
            for name in host_names
        )
        self.allowed_origins: frozenset[str] = frozenset(
            f"http://{authority}" for authority in self.allowed_authorities
        )


class _WorkbenchHTTPServerV6(_WorkbenchHTTPServer):
    """IPv6 loopback `ThreadingHTTPServer` bound to `::1`."""

    address_family = socket.AF_INET6


def _select_server_class(host: str) -> type[_WorkbenchHTTPServer]:
    """Select IPv6 or IPv4 loopback HTTP server class matching `host`."""
    return _WorkbenchHTTPServerV6 if host == "::1" else _WorkbenchHTTPServer


def _format_server_url(host: str, port: int) -> str:
    """Format an HTTP URL bracketing literal IPv6 host addresses."""
    formatted_host = f"[{host}]" if ":" in host else host
    return f"http://{formatted_host}:{port}/"


class _WorkbenchHandler(BaseHTTPRequestHandler):
    """HTTP handler serving `/` and `/api/{advise,phase_map,calibrate}`."""

    def log_message(self, *args: object, **kwargs: object) -> None:
        """Silence default stderr request logging during CLI/test runs."""
        _ = (args, kwargs)

    def _state(self) -> _WorkbenchServerState:
        """Return typed workbench session state attached to the server."""
        return cast("_WorkbenchHTTPServer", self.server).workbench_state

    def _send_bytes(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        """Write an HTTP response with explicit status, type, and length."""
        self.send_response(int(status))
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: HTTPStatus, payload: Mapping[str, object]) -> None:
        """Serialize `payload` as UTF-8 JSON and transmit."""
        self._send_bytes(
            status,
            json.dumps(payload).encode("utf-8"),
            "application/json; charset=utf-8",
        )

    def _read_json_body(
        self, max_bytes: int
    ) -> tuple[HTTPStatus | None, dict[str, object]]:
        """Read and parse a size-bounded JSON POST body."""
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"}
        if content_length < 0:
            return HTTPStatus.BAD_REQUEST, {"error": "Negative Content-Length"}
        if content_length > max_bytes:
            return HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {
                "error": f"Payload exceeds {max_bytes} byte limit"
            }
        try:
            decoded = json.loads(self.rfile.read(content_length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"}
        mapped = as_mapping(decoded)
        if mapped is None:
            return HTTPStatus.BAD_REQUEST, {"error": "Expected JSON object body"}
        return None, dict(mapped)

    def _reject_untrusted_request(self, *, require_json: bool = False) -> bool:
        """Refuse non-loopback Host, foreign Origin, and non-JSON POST payloads."""
        server = cast("_WorkbenchHTTPServer", self.server)
        host_headers = self.headers.get_all("Host") or []
        if (
            len(host_headers) != 1
            or host_headers[0].strip().lower() not in server.allowed_authorities
        ):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden Host header"})
            self.close_connection = True
            return True
        origin_headers = self.headers.get_all("Origin") or []
        if len(origin_headers) > 1 or (
            origin_headers
            and origin_headers[0].strip().lower() not in server.allowed_origins
        ):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden Origin header"})
            self.close_connection = True
            return True
        if require_json:
            ct_headers = self.headers.get_all("Content-Type") or []
            media_type = (
                ct_headers[0].split(";", 1)[0].strip().lower()
                if len(ct_headers) == 1
                else ""
            )
            if media_type != "application/json":
                self._send_json(
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                    {"error": "POST requires Content-Type: application/json"},
                )
                self.close_connection = True
                return True
        return False

    def do_GET(self) -> None:
        """Serve the pre-hydrated live Fusion Workbench HTML document."""
        if self._reject_untrusted_request():
            return
        if self.path not in ("/", "/index.html"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return
        state = self._state()
        active_measurements, active_sweep = state.snapshot()
        html_doc = render_workbench_html(
            state.profile,
            state.chip_spec,
            active_sweep,
            mode="live",
            measurements=active_measurements,
        )
        self._send_bytes(
            HTTPStatus.OK, html_doc.encode("utf-8"), "text/html; charset=utf-8"
        )

    def do_POST(self) -> None:
        """Dispatch JSON POST requests to live Python advisor endpoints."""
        if self._reject_untrusted_request(require_json=True):
            return
        max_bytes = (
            MAX_TRACE_UPLOAD_JSON_BODY_BYTES
            if self.path == "/api/calibrate"
            else MAX_JSON_BODY_BYTES
        )
        err_status, body = self._read_json_body(max_bytes)
        if err_status is not None:
            self._send_json(err_status, body)
            return
        try:
            status, payload = _dispatch_post_route(self._state(), self.path, body)
            self._send_json(status, payload)
        except (errors.MegakernelConfigError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def create_workbench_server(
    *,
    model: str | ModelProfile,
    chip: str | ChipSpec = DEFAULT_CHIP,
    host: str = DEFAULT_SERVE_HOST,
    port: int = DEFAULT_SERVE_PORT,
    measurements: str | Path | MeasurementsData | None = None,
    base_workload: WorkloadSpec | None = None,
) -> ThreadingHTTPServer:
    """Create a loopback-bound `ThreadingHTTPServer` for the workbench."""
    safe_host = validate_loopback_host(host)
    if port < 0 or port > MAX_TCP_PORT:
        msg = f"--port must be in [0, {MAX_TCP_PORT}], got {port}"
        raise errors.MegakernelConfigError(msg)
    profile = resolve_model_profile(model)
    chip_spec = resolve_chip_spec(chip)
    loaded_measurements = (
        measurements
        if measurements is None or type(measurements) is MeasurementsData
        else load_measurements(measurements, chip_name=chip_spec.name)
    )
    server_cls = _select_server_class(safe_host)
    return server_cls(
        (safe_host, port),
        _WorkbenchServerState(
            profile,
            chip_spec,
            measurements=loaded_measurements,
            base_workload=base_workload,
        ),
    )


def run_workbench_server(
    *,
    model: str | ModelProfile,
    chip: str | ChipSpec = DEFAULT_CHIP,
    options: WorkbenchServerOptions | None = None,
) -> int:
    """Start the loopback Fusion Workbench server until interrupted."""
    server_options = options or WorkbenchServerOptions()
    server = create_workbench_server(
        model=model,
        chip=chip,
        host=server_options.host,
        port=server_options.port,
        measurements=server_options.measurements,
        base_workload=server_options.base_workload,
    )
    bound_host, bound_port = server.server_address[:2]
    url = _format_server_url(str(bound_host), bound_port)
    sys.stderr.write(f"Megakernel advisor workbench listening at {url}\n")
    sys.stderr.flush()
    if server_options.open_browser:
        webbrowser.open(url)
    try:
        with suppress(KeyboardInterrupt):
            server.serve_forever()
    finally:
        server.server_close()
    return 0
