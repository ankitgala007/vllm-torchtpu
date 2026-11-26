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
"""HTTP API, static export, and CLI guard tests for the Python-backed workbench."""

from __future__ import annotations

import base64
import dataclasses
import gzip
import http.client
import json
import re
import socket
import tempfile
import threading
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, cast
from xml.parsers import expat

import pytest

from tests.megakernel.test_advisor_calibrate import (
    _build_perfetto_trace,
    _build_xplane_bytes,
)
from vllm_torchtpu.megakernel import advisor
from vllm_torchtpu.megakernel.advisor.regimes import _evaluate_sweep_workloads
from vllm_torchtpu.megakernel.advisor.serve import (
    DEFAULT_SERVE_HOST,
    DEFAULT_SERVE_PORT,
    MAX_TCP_PORT,
    _format_server_url,
    _select_server_class,
    _workload_from_json,
    validate_loopback_host,
)
from vllm_torchtpu.megakernel.advisor.verdict import ROUND_US_DECIMALS
from vllm_torchtpu.megakernel.core import errors
from vllm_torchtpu.megakernel.core.exec_spec import Tiles

if TYPE_CHECKING:
    from collections.abc import Generator

SVG_BLOCK_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL)
ADVISOR_DATA_RE = re.compile(
    r'<script\s+id="advisor-data"\s+type="application/json">(.*?)</script>',
    re.DOTALL,
)
BANNED_JS_PHYSICS_SYMBOLS: tuple[str, ...] = (
    "evaluateWorkload",
    "computePerTokenVmem",
    "expertsHitBusiest",
    "allReduceCost",
    "dsaStageSeconds",
    "traceEventsToMeas",
    "buildLiveBucketSchedule",
)
HTTP_STATUS_OK = 200
HTTP_STATUS_BAD_REQUEST = 400
HTTP_STATUS_PAYLOAD_TOO_LARGE = 413
ARGPARSE_USAGE_EXIT_CODE = 2
TEST_IPV6_PORT = 8765
INVALID_BATCH_FLOAT = 16.9
DP_PREFILL_SIZE = 2
TP_PREFILL_SIZE = 4
EP_PREFILL_SIZE = 8
QWEN_SMALL_BATCH = 4
QWEN_HIGH_TOKENS = 64
QWEN_CONTEXT_4K = 4096
QWEN_LONG_PREFILL_ISL = 16384
QWEN_PREFILL_PP_8 = 8
QWEN_TP_EP_8 = 8
HOST_HEAD_PER_OP_US = 120.0
HOST_HEAD_FUSED_US = 20.0
HOST_HEAD_DELTA_EXPECTED_US = -(HOST_HEAD_PER_OP_US - HOST_HEAD_FUSED_US)
CALIBRATED_HOST_HEAD_PER_OP_US = 45.0
WATERFALL_RESIDUAL_TOL_US = 0.5 * (10.0 ** (-ROUND_US_DECIMALS))
HTTP_STATUS_FORBIDDEN = 403
HTTP_STATUS_UNSUPPORTED_MEDIA_TYPE = 415


def _expect_dict(value: object) -> dict[str, object]:
    """Require an exact `dict` instance and return it narrowed for typing."""
    assert type(value) is dict
    return cast("dict[str, object]", value)


def _expect_list(value: object) -> list[object]:
    """Require an exact `list` instance and return it narrowed for typing."""
    assert type(value) is list
    return cast("list[object]", value)


@contextmanager
def _running_workbench_server(
    model_slug: str = "qwen3.5-397b",
    chip_name: str = "tpu7x",
) -> Generator[tuple[str, int]]:
    """Start an ephemeral loopback workbench server and yield `(host, port)`."""
    server = advisor.create_workbench_server(
        model=model_slug,
        chip=chip_name,
        host="127.0.0.1",
        port=0,
    )
    host = str(server.server_address[0])
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield host, port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _get_text(host: str, port: int, path: str) -> tuple[int, str]:
    """Send an HTTP GET request over loopback and return `(status, body_text)`."""
    conn = http.client.HTTPConnection(host, port, timeout=15.0)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8")
    finally:
        conn.close()


def _post_json(
    host: str,
    port: int,
    path: str,
    payload: dict[str, object],
) -> tuple[int, dict[str, object]]:
    """Send a JSON HTTP POST request and return `(status_code, decoded_json)`."""
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=30.0)
    try:
        conn.request(
            "POST",
            path,
            body=body,
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw)
    finally:
        conn.close()


@pytest.mark.parametrize("model_slug", sorted(advisor.MODEL_PRESETS))
def test_serve_api_advise_matches_python_api(model_slug: str) -> None:
    """Verify `POST /api/advise` matches `advisor.advise()` for a preset."""
    profile = advisor.resolve_model_profile(model_slug)
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    decode_layout = advisor.DEPLOYMENT_PRESETS[model_slug].decode
    workload = advisor.WorkloadSpec(
        phase="decode",
        batch=16,
        context=8192,
        tp=decode_layout.tp,
        ep=decode_layout.ep,
        dp=decode_layout.dp,
        pp=decode_layout.pp,
        dcp=decode_layout.dcp,
        pcp=decode_layout.pcp,
    )
    report = advisor.advise(profile, workload, chip_spec)
    expected_report = json.loads(json.dumps(report.to_dict()))
    expected_waterfall = json.loads(
        json.dumps(dataclasses.asdict(advisor.workbench.compute_waterfall_bars(report)))
    )
    with _running_workbench_server(model_slug=model_slug) as (host, port):
        get_status, html_text = _get_text(host, port, "/")
        assert get_status == HTTP_STATUS_OK
        match = ADVISOR_DATA_RE.search(html_text)
        assert match is not None
        seed = json.loads(match.group(1).replace("<\\/", "</"))
        assert seed["mode"] == "live"
        assert seed["model"] == model_slug
        default_eval = _expect_dict(seed["default_eval"])
        assert "zero_floor_report" not in default_eval
        assert set(default_eval) == {"report", "waterfall"}

        status, response_body = _post_json(
            host,
            port,
            "/api/advise",
            {
                "phase": "decode",
                "batch": 16,
                "context": 8192,
                "tp": decode_layout.tp,
                "ep": decode_layout.ep,
                "dp": decode_layout.dp,
                "pp": decode_layout.pp,
                "dcp": decode_layout.dcp,
                "pcp": decode_layout.pcp,
            },
        )
        assert status == HTTP_STATUS_OK
        assert set(response_body) == {"report", "waterfall"}
        assert response_body["report"] == expected_report
        assert response_body["waterfall"] == expected_waterfall


def test_serve_api_phase_map_matches_bucket_schedule() -> None:
    """Verify `POST /api/phase_map` verdicts and bucket schedule match Python."""
    model_slug = "qwen3.5-397b"
    profile = advisor.resolve_model_profile(model_slug)
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    decode_layout = advisor.DEPLOYMENT_PRESETS[model_slug].decode
    sweep = advisor.advise_regimes(model_slug, "tpu7x")
    expected_schedule = advisor.build_bucket_schedule(sweep).to_dict()

    with _running_workbench_server(model_slug=model_slug) as (host, port):
        status, payload = _post_json(
            host,
            port,
            "/api/phase_map",
            {
                "phase": "decode",
                "tp": decode_layout.tp,
                "ep": decode_layout.ep,
                "dp": decode_layout.dp,
                "pp": decode_layout.pp,
                "dcp": decode_layout.dcp,
                "pcp": decode_layout.pcp,
            },
        )
        assert status == HTTP_STATUS_OK
        assert payload["token_grid"] == list(advisor.workbench.PHASE_TOKEN_GRID)
        assert payload["context_grid"] == list(advisor.workbench.PHASE_CONTEXT_GRID)
        assert payload["bucket_schedule"] == expected_schedule
        cells = _expect_list(payload["cells"])
        assert cells
        sample_cell = _expect_dict(cells[0])
        tokens_val = sample_cell["tokens"]
        context_val = sample_cell["context"]
        assert type(tokens_val) is int
        assert type(context_val) is int
        direct = advisor.advise(
            profile,
            advisor.WorkloadSpec(
                phase="decode",
                batch=tokens_val * decode_layout.dp,
                context=context_val,
                tp=decode_layout.tp,
                ep=decode_layout.ep,
                dp=decode_layout.dp,
                pp=decode_layout.pp,
                dcp=decode_layout.dcp,
                pcp=decode_layout.pcp,
            ),
            chip_spec,
        )
        assert sample_cell["recommended_scope"] == direct.recommended_scope
        assert sample_cell["fastest_scope"] == direct.fastest_scope
        assert sample_cell["core_ready_scope"] == direct.core_ready_scope
        assert sample_cell["core_support"] == direct.core_support


@pytest.mark.parametrize(
    ("filename", "trace_kind"),
    [
        pytest.param("sample.json", "perfetto_json", id="perfetto-json"),
        pytest.param("sample.json.gz", "perfetto_gz", id="perfetto-json-gz"),
        pytest.param("sample.xplane.pb", "xplane", id="xplane-pb"),
    ],
)
def test_serve_api_calibrate_parses_trace_formats(
    filename: str,
    trace_kind: str,
    tmp_path: Path,
) -> None:
    """Verify `POST /api/calibrate` parses trace formats and activates priors."""
    perfetto_bytes = json.dumps(_build_perfetto_trace(synthetic_default=True)).encode(
        "utf-8"
    )
    if trace_kind == "xplane":
        raw_bytes = _build_xplane_bytes(synthetic_default=True)
        src_path = tmp_path / "sample.xplane.pb"
    else:
        raw_bytes = (
            gzip.compress(perfetto_bytes)
            if trace_kind == "perfetto_gz"
            else perfetto_bytes
        )
        src_path = tmp_path / "sample.json"
    src_path.write_bytes(perfetto_bytes if trace_kind != "xplane" else raw_bytes)
    expected = advisor.calibrate_trace(
        src_path,
        options=advisor.CalibrateOptions(chip="tpu7x", model="qwen3.5-397b"),
    )

    with _running_workbench_server(model_slug="qwen3.5-397b") as (host, port):
        status, body = _post_json(
            host,
            port,
            "/api/calibrate",
            {
                "filename": filename,
                "content_base64": base64.b64encode(raw_bytes).decode("ascii"),
            },
        )
        assert status == HTTP_STATUS_OK
        raw_meas = _expect_dict(body["measurements"])
        assert "launch_gap_us" in raw_meas
        assert {key: val for key, val in raw_meas.items() if key != "source"} == {
            key: val for key, val in expected.items() if key != "source"
        }

        advise_status, advise_body = _post_json(
            host,
            port,
            "/api/advise",
            {"phase": "decode", "batch": 16, "context": 8192},
        )
        assert advise_status == HTTP_STATUS_OK
        advise_report = _expect_dict(advise_body["report"])
        advise_metrics = _expect_dict(advise_report["metrics"])
        launch_metric = _expect_dict(advise_metrics["launch_gap_us"])
        assert launch_metric["tag"] == "MEASURED"


def test_serve_api_calibrate_rejects_bad_payloads_and_cleans_tempdirs() -> None:
    """Verify `POST /api/calibrate` rejects corrupt/traversal/oversized payloads."""
    perfetto_bytes = json.dumps(_build_perfetto_trace(synthetic_default=True)).encode(
        "utf-8"
    )
    temp_root = Path(tempfile.gettempdir())
    before_upload_dirs = {entry.name for entry in temp_root.glob("mka_wb_upload_*")}

    with _running_workbench_server(model_slug="qwen3.5-397b") as (host, port):
        bad_status, bad_body = _post_json(
            host,
            port,
            "/api/calibrate",
            {
                "filename": "corrupt.json",
                "content_base64": base64.b64encode(b"{not valid json").decode("ascii"),
            },
        )
        assert bad_status == HTTP_STATUS_BAD_REQUEST
        assert "Invalid JSON upload" in str(bad_body["error"])

        trav_status, trav_body = _post_json(
            host,
            port,
            "/api/calibrate",
            {
                "filename": "../evil.json",
                "content_base64": base64.b64encode(perfetto_bytes).decode("ascii"),
            },
        )
        assert trav_status == HTTP_STATUS_BAD_REQUEST
        assert "Invalid upload filename" in str(trav_body["error"])

        oversized_len = advisor.serve.MAX_TRACE_UPLOAD_JSON_BODY_BYTES + 1024
        conn = http.client.HTTPConnection(host, port, timeout=15.0)
        try:
            conn.putrequest("POST", "/api/calibrate")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(oversized_len))
            conn.endheaders()
            resp = conn.getresponse()
            assert resp.status == HTTP_STATUS_PAYLOAD_TOO_LARGE
        finally:
            conn.close()

    after_upload_dirs = {entry.name for entry in temp_root.glob("mka_wb_upload_*")}
    assert after_upload_dirs - before_upload_dirs == set()


def test_workbench_static_html_embeds_snapshot_without_physics_js(
    tmp_path: Path,
) -> None:
    """Verify `--workbench-html` and `serve --export-html` embed zero JS math."""
    wb_html_path = tmp_path / "workbench_cli.html"
    serve_export_path = tmp_path / "workbench_serve.html"
    zero_js_html_path = tmp_path / "audit_zero_js.html"

    wb_exit_code = advisor.main(
        [
            "--model",
            "qwen3.5-397b",
            "--regime-sweep",
            "--workbench-html",
            str(wb_html_path),
            "--html",
            str(zero_js_html_path),
        ]
    )
    assert wb_exit_code == 0
    serve_exit_code = advisor.main(
        [
            "serve",
            "--model",
            "qwen3.5-397b",
            "--chip",
            "tpu7x",
            "--export-html",
            str(serve_export_path),
        ]
    )
    assert serve_exit_code == 0

    audit_html = zero_js_html_path.read_text(encoding="utf-8")
    assert "<script" not in audit_html.lower()

    css_source = advisor.assets.load_workbench_css()
    assert ":root[data-theme-light]" in css_source

    js_source = advisor.assets.load_workbench_js()
    for banned_symbol in BANNED_JS_PHYSICS_SYMBOLS:
        assert banned_symbol not in js_source

    for out_path in (wb_html_path, serve_export_path):
        wb_html = out_path.read_text(encoding="utf-8")
        assert wb_html.startswith("<!DOCTYPE html>")
        assert ":root[data-theme-light]" in wb_html
        assert 'id="view-workbench"' in wb_html
        assert 'id="wb-vmem-arena-svg"' in wb_html
        match = ADVISOR_DATA_RE.search(wb_html)
        assert match is not None
        seed = json.loads(match.group(1).replace("<\\/", "</"))
        assert seed["mode"] == "static"
        assert seed["model"] == "qwen3.5-397b"
        default_eval = _expect_dict(seed["default_eval"])
        assert "zero_floor_report" not in default_eval
        assert set(default_eval) == {"report", "waterfall"}
        first_regime = _expect_dict(_expect_list(seed["regimes"])[0])
        first_workload = advisor.specs.workload_spec_from_mapping(
            _expect_dict(first_regime["workload"])
        )
        expected_seed_bars = advisor.workbench.compute_waterfall_bars(
            advisor.advise("qwen3.5-397b", first_workload, "tpu7x")
        )
        assert default_eval["waterfall"] == json.loads(
            json.dumps(dataclasses.asdict(expected_seed_bars))
        )
        for raw_eval in _expect_list(seed["regime_evals"]):
            assert set(_expect_dict(raw_eval)) == {"report", "waterfall"}
        assert "bucket_schedule" not in seed["phase_map"]
        assert seed["bucket_schedule"]["schema"] == advisor.BUCKET_SCHEDULE_SCHEMA
        is_final = True
        for svg_markup in SVG_BLOCK_RE.findall(wb_html):
            parser = expat.ParserCreate()
            parser.Parse(svg_markup, is_final)


@pytest.mark.parametrize(
    ("argv_template", "error_pattern"),
    [
        pytest.param(
            ["serve", "--model", "qwen3.5-397b", "--host", f"{0}.0.0.0"],
            r"--host must be loopback",
            id="serve-host-wildcard",
        ),
        pytest.param(
            ["serve", "--model", "qwen3.5-397b", "--host", "203.0.113.10"],
            r"--host must be loopback",
            id="serve-host-public-ip",
        ),
        pytest.param(
            ["serve", "--model", "qwen3.5-397b", "--host", ""],
            r"--host must be loopback",
            id="serve-host-empty",
        ),
        pytest.param(
            ["serve", "--model", "qwen3.5-397b", "--port", "-1"],
            rf"--port must be in \[0, {MAX_TCP_PORT}\]",
            id="serve-port-negative",
        ),
        pytest.param(
            ["serve", "--model", "qwen3.5-397b", "--port", "70000"],
            rf"--port must be in \[0, {MAX_TCP_PORT}\]",
            id="serve-port-above-max",
        ),
        pytest.param(
            ["serve", "--model", "qwen3.5-397b", "--chip", ""],
            r"--chip must not be empty",
            id="serve-chip-empty",
        ),
        pytest.param(
            ["serve", "--model", "qwen3.5-397b", "--export-html", ""],
            r"--export-html requires a non-empty file path",
            id="serve-export-html-empty",
        ),
        pytest.param(
            ["serve", "--model", "qwen3.5-397b", "--export-html", "{cwd_dir}"],
            r"--export-html path is a directory",
            id="serve-export-html-dir",
        ),
        pytest.param(
            ["serve", "--model", "qwen3.5-397b", "--export-html", "-"],
            r"--export-html requires a non-empty file path, not '-' \(stdout\)",
            id="serve-export-html-stdout",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--workbench-html", ""],
            r"--workbench-html requires a non-empty file path",
            id="workbench-html-empty",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--workbench-html", "{cwd_dir}"],
            r"--workbench-html path is a directory",
            id="workbench-html-dir",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--workbench-html", "-"],
            r"--workbench-html requires a non-empty file path, not '-' \(stdout\)",
            id="workbench-html-stdout",
        ),
    ],
)
def test_serve_cli_enforces_loopback_bind_and_validates_flags(
    argv_template: list[str],
    error_pattern: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `advisor serve` and `--workbench-html` reject bad host/port/paths."""
    cwd_dir = tmp_path / "cwd_serve_clean"
    cwd_dir.mkdir()
    monkeypatch.chdir(cwd_dir)

    argv = [str(cwd_dir) if arg == "{cwd_dir}" else arg for arg in argv_template]
    with pytest.raises(errors.MegakernelConfigError, match=error_pattern):
        advisor.main(argv)
    assert list(cwd_dir.iterdir()) == []


def test_serve_cli_supports_config_flag_and_rejects_mutual_exclusion(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `advisor serve --config` works, calibrates, and enforces exclusivity."""
    snapshot_path = (
        Path(__file__).resolve().parent
        / "data"
        / "advisor"
        / "hf_configs"
        / "qwen3.5-397b.json"
    )
    cfg_dir = tmp_path / "custom_qwen_dir"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    hf_cfg_path = cfg_dir / "config.json"
    hf_cfg_path.write_text(
        json.dumps(json.loads(snapshot_path.read_text(encoding="utf-8"))["config"]),
        encoding="utf-8",
    )
    export_path = tmp_path / "config_workbench.html"
    exit_code = advisor.main(
        [
            "serve",
            "--config",
            str(hf_cfg_path),
            "--export-html",
            str(export_path),
        ]
    )
    assert exit_code == 0
    html_text = export_path.read_text(encoding="utf-8")
    match = ADVISOR_DATA_RE.search(html_text)
    assert match is not None
    seed = json.loads(match.group(1))
    assert seed["mode"] == "static"

    profile = dataclasses.replace(
        advisor.resolve_model_profile(hf_cfg_path), name="custom_qwen_dir"
    )
    assert profile.name not in advisor.MODEL_PRESETS
    server = advisor.create_workbench_server(
        model=profile, chip="tpu7x", host="127.0.0.1", port=0
    )
    host = str(server.server_address[0])
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        perfetto_bytes = json.dumps(
            _build_perfetto_trace(synthetic_default=True)
        ).encode("utf-8")
        cal_status, cal_body = _post_json(
            host,
            port,
            "/api/calibrate",
            {
                "filename": "cfg_trace.json",
                "content_base64": base64.b64encode(perfetto_bytes).decode("ascii"),
            },
        )
        assert cal_status == HTTP_STATUS_OK
        cal_meas = _expect_dict(cal_body["measurements"])
        assert "launch_gap_us" in cal_meas
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)

    with pytest.raises(SystemExit, match=r"^2$") as exc_info:
        advisor.main(
            [
                "serve",
                "--model",
                "qwen3.5-397b",
                "--config",
                str(hf_cfg_path),
            ]
        )
    assert exc_info.value.code == ARGPARSE_USAGE_EXIT_CODE
    assert "not allowed with argument --model" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("empty_flag", "error_pattern"),
    [
        pytest.param("--model", r"^--model must not be empty$", id="empty-model"),
        pytest.param(
            "--config", r"^--config path must not be empty$", id="empty-config"
        ),
        pytest.param("--hf-repo", r"^--hf-repo must not be empty$", id="empty-hf-repo"),
    ],
)
def test_serve_cli_rejects_empty_source_flag(
    empty_flag: str,
    error_pattern: str,
) -> None:
    """Verify `advisor serve` rejects empty model/config/hf-repo flags."""
    with pytest.raises(errors.MegakernelConfigError, match=error_pattern):
        advisor.main(["serve", empty_flag, ""])


def _ipv6_loopback_available() -> bool:
    """Return True when the local network stack supports binding `::1`."""
    if not socket.has_ipv6:
        return False
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
            probe.bind(("::1", 0))
    except OSError:
        return False
    return True


def test_serve_ipv6_loopback_address_family_and_url_formatting() -> None:
    """Verify `::1` uses AF_INET6 socket family and bracketed browser URL."""
    assert "MAX_TCP_PORT" in advisor.serve.__all__
    assert validate_loopback_host("::1") == "::1"
    assert _select_server_class("::1").address_family == socket.AF_INET6
    assert _select_server_class("127.0.0.1").address_family == socket.AF_INET
    assert (
        _format_server_url("::1", TEST_IPV6_PORT) == f"http://[::1]:{TEST_IPV6_PORT}/"
    )
    assert (
        _format_server_url("127.0.0.1", TEST_IPV6_PORT)
        == f"http://127.0.0.1:{TEST_IPV6_PORT}/"
    )
    if not _ipv6_loopback_available():
        ipv6_err_re = (
            r"(?:Cannot assign|Address family|not supported|Invalid|Permission|Network)"
        )
        with pytest.raises(OSError, match=ipv6_err_re):
            advisor.create_workbench_server(model="qwen3.5-397b", host="::1", port=0)
        return
    server = advisor.create_workbench_server(model="qwen3.5-397b", host="::1", port=0)
    bound_host = str(server.server_address[0])
    bound_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, html_text = _get_text(bound_host, bound_port, "/")
        assert status == HTTP_STATUS_OK
        assert 'id="advisor-data"' in html_text
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def test_serve_measurements_chip_scope_and_workbench_html_propagation(
    tmp_path: Path,
) -> None:
    """Verify chip-scoped measurement checks and calibrated HTML seed propagation."""
    with pytest.raises(
        errors.MegakernelConfigError,
        match=r"No bundled architectural priors found for chip 'v6e'",
    ):
        advisor.create_workbench_server(
            model="qwen3.5-397b", chip="v6e", measurements="bundled"
        )

    bundled_html_path = tmp_path / "bundled_workbench.html"
    assert (
        advisor.main(
            [
                "serve",
                "--model",
                "qwen3.5-397b",
                "--measurements",
                "bundled",
                "--export-html",
                str(bundled_html_path),
            ]
        )
        == 0
    )
    bundled_match = ADVISOR_DATA_RE.search(
        bundled_html_path.read_text(encoding="utf-8")
    )
    assert bundled_match is not None
    bundled_seed = json.loads(bundled_match.group(1))
    assert bundled_seed["default_eval"] == bundled_seed["regime_evals"][0]
    bundled_lg = bundled_seed["default_eval"]["report"]["metrics"]["launch_gap_us"]
    assert bundled_lg["value"] == 1.0
    assert "tpu7x_reference_priors" in bundled_lg["source"]

    xplane_path = tmp_path / "calibrated.xplane.pb"
    xplane_path.write_bytes(_build_xplane_bytes(synthetic_default=True))
    calibrated_json_path = tmp_path / "calibrated.json"
    advisor.calibrate_trace(
        xplane_path,
        calibrated_json_path,
        options=advisor.CalibrateOptions(chip="tpu7x", model="qwen3.5-397b"),
    )

    wb_html_path = tmp_path / "calibrated_workbench.html"
    serve_html_path = tmp_path / "calibrated_serve.html"
    assert (
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--regime-sweep",
                "--measurements",
                str(calibrated_json_path),
                "--workbench-html",
                str(wb_html_path),
            ]
        )
        == 0
    )
    assert (
        advisor.main(
            [
                "serve",
                "--model",
                "qwen3.5-397b",
                "--measurements",
                str(calibrated_json_path),
                "--export-html",
                str(serve_html_path),
            ]
        )
        == 0
    )

    for html_path in (wb_html_path, serve_html_path):
        match = ADVISOR_DATA_RE.search(html_path.read_text(encoding="utf-8"))
        assert match is not None
        seed = json.loads(match.group(1))
        regime_evals = _expect_list(seed["regime_evals"])
        assert regime_evals
        assert seed["default_eval"] == regime_evals[0]
        assert seed["default_eval"]["report"]["metrics"]["launch_gap_us"]["tag"] == (
            "MEASURED"
        )
        for raw_entry in regime_evals:
            entry_dict = _expect_dict(raw_entry)
            assert "zero_floor_report" not in entry_dict
            report = _expect_dict(entry_dict["report"])
            metrics_map = _expect_dict(report["metrics"])
            launch_metric = _expect_dict(metrics_map["launch_gap_us"])
            vmem_budget = report["vmem_budget_mib"]
            per_tok_vmem = report["per_token_vmem_bytes"]
            assert launch_metric["tag"] == "MEASURED"
            assert type(vmem_budget) is float or type(vmem_budget) is int
            assert type(per_tok_vmem) is int
            assert vmem_budget > 0.0
            assert per_tok_vmem >= 0


@pytest.mark.parametrize(
    ("payload", "error_fragment"),
    [
        pytest.param({"eta_dense": 0.0}, "EfficiencySpec.eta_dense", id="zero-eta"),
        pytest.param(
            {"batch": INVALID_BATCH_FLOAT},
            "batch must be an integer",
            id="float-batch",
        ),
        pytest.param(
            {"vmem_alias": "false"},
            "vmem_alias must be a boolean",
            id="string-bool",
        ),
        pytest.param({"phase": ""}, "Unsupported phase", id="empty-phase"),
        pytest.param(
            {"dispatch_regime": ""},
            "Unsupported dispatch_regime",
            id="empty-dispatch-regime",
        ),
        pytest.param(
            {"tiles": {"bad": 1}},
            "WorkloadSpec.tiles must be None or Tiles",
            id="invalid-tiles",
        ),
    ],
)
def test_serve_api_rejects_invalid_json_types_and_zero_efficiencies(
    payload: dict[str, object],
    error_fragment: str,
) -> None:
    """Verify `POST /api/advise` fails closed on invalid JSON payload fields."""
    with _running_workbench_server(model_slug="qwen3.5-397b") as (host, port):
        status, body = _post_json(host, port, "/api/advise", payload)
        assert status == HTTP_STATUS_BAD_REQUEST
        assert error_fragment in str(body["error"])


def test_coerce_workload_preserves_valid_tiles() -> None:
    """Verify workload mapping parser preserves valid `Tiles` instances."""
    default_tiles = Tiles()
    coerced = advisor.specs.workload_spec_from_mapping(
        {"phase": "decode", "batch": 8, "tiles": default_tiles}
    )
    assert coerced.tiles is default_tiles
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    payload = advisor.workbench.evaluate_workbench_payload(
        profile, {"phase": "decode", "batch": 8, "tiles": default_tiles}, chip_spec
    )
    assert set(payload) == {"report", "waterfall"}
    expected_bars = advisor.workbench.compute_waterfall_bars(
        advisor.advise(profile, coerced, chip_spec)
    )
    assert payload["waterfall"] == dataclasses.asdict(expected_bars)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(
            {
                "phase": "prefill",
                "dp": DP_PREFILL_SIZE,
                "tp": TP_PREFILL_SIZE,
                "ep": EP_PREFILL_SIZE,
            },
            id="prefill-dp2",
        ),
        pytest.param(
            {
                "phase": "verify",
                "dp": 1,
                "tp": EP_PREFILL_SIZE,
                "ep": EP_PREFILL_SIZE,
                "spec_tokens": 0,
            },
            id="verify-spec0",
        ),
    ],
)
def test_phase_map_supports_dp_gt_1_prefill_and_verify(
    payload: dict[str, object],
) -> None:
    """Verify `POST /api/phase_map` succeeds without invalid cells on prefill/verify."""
    with _running_workbench_server(model_slug="qwen3.5-397b") as (host, port):
        status, response_body = _post_json(host, port, "/api/phase_map", payload)
        assert status == HTTP_STATUS_OK
        cells = _expect_list(response_body["cells"])
        assert cells
        for raw_cell in cells:
            cell_dict = _expect_dict(raw_cell)
            assert not str(cell_dict["verdict"]).startswith("invalid_config(")


def test_workbench_html_escapes_script_breakout_and_html_comments() -> None:
    """Verify `render_workbench_html` escapes `</script>` and `<!--` in seed JSON."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    sweep = dataclasses.replace(
        advisor.advise_regimes(profile, chip_spec),
        model="evil</script><!--<script>",
    )
    html_text = advisor.render_workbench_html(profile, chip_spec, sweep, mode="static")
    match = ADVISOR_DATA_RE.search(html_text)
    assert match is not None
    raw_seed = match.group(1)
    assert "</script>" not in raw_seed.lower()
    assert "<!--" not in raw_seed
    decoded = json.loads(raw_seed)
    assert decoded["model"] == "evil</script><!--<script>"


def _assert_workbench_ui_strings(wb_html: str) -> None:
    """Assert JS Waterfall, arena/label/swap wiring, and theme CSS contracts."""
    css_source = advisor.assets.load_workbench_css()
    assert ":root[data-theme-light]" in css_source
    assert ":root[data-theme-light]" in wb_html

    js_source = advisor.assets.load_workbench_js()
    for token in (
        "Launch, Host & Fill/Drain Delta",
        "host_head_us",
        "Overlap / Parallelism Delta",
        "netD - rawSum",
        'viewBox="0 0 760 162"',
        'y2="154"',
        "core_support",
        "core_ready_scope",
        "core_blockers",
        "rep.binding_unit",
        "wbOnArenaScope",
        "syncArenaScope",
        "lbl-phase",
        "lbl-dma",
        "lbl-alias",
        "syncFromRegime(S.pinA)",
    ):
        assert token in js_source
    assert "mxu" not in js_source.lower()
    arena_match = re.search(
        r"function renderArena\([^)]*\)\s*\{(.*?)\n  \}",
        js_source,
        re.DOTALL,
    )
    assert arena_match is not None
    assert "|| rep.recommended_scope" not in arena_match.group(1)
    assert "|| 'none'" not in js_source
    assert 'onchange="wbOnArenaScope()"' in wb_html
    context_input_match = re.search(r'<input[^>]*id="ctl-context"[^>]*/?>', wb_html)
    assert context_input_match is not None
    assert 'step="1"' in context_input_match.group(0)
    waterfall_match = re.search(
        r"function renderWaterfall\([^)]*\)\s*\{(.*?)\n  \}",
        js_source,
        re.DOTALL,
    )
    assert waterfall_match is not None
    waterfall_body = waterfall_match.group(1)
    assert "evA.waterfall" in waterfall_body
    single_regime_branch = waterfall_body.split("} else {", 1)[0]
    assert "evA.waterfall" in single_regime_branch
    for waterfall_field in (
        "target_scope",
        "baseline_scope",
        "compute_delta",
        "hbm_delta",
        "comm_delta",
        "host_head_delta",
        "overlap_delta",
        "net_delta",
    ):
        assert waterfall_field in single_regime_branch
    assert "scA.compute_us - scB.compute_us" not in single_regime_branch
    assert re.search(
        r"S\.phaseMapMode\s*===\s*'core_ready'\s*\?\s*"
        r"c\.core_ready_scope\s*:\s*c\.recommended_scope",
        js_source,
    )
    select_match = re.search(
        r'<select[^>]*id="wb-phase-map-mode"[^>]*>(.*?)</select>',
        wb_html,
        re.DOTALL,
    )
    assert select_match is not None
    select_body = select_match.group(1)
    assert '<option value="recommended">Physics Winner</option>' in select_body
    assert '<option value="core_ready">Core-Ready Today</option>' in select_body
    assert "TOKENS/S/CHIP" in wb_html
    script_match = re.search(r"<script>\s*(.*?)\s*</script>", wb_html, re.DOTALL)
    assert script_match is not None
    page_script = script_match.group(1)
    assert "pm.token_grid" in page_script
    assert "pm.context_grid" in page_script


def test_workbench_waterfall_overlap_bar_and_core_ready_phase_map_mode() -> None:
    """Verify Core-Ready phase map, clean labels, and real outside-core blocker UI."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(profile, chip_spec)
    wb_html = advisor.render_workbench_html(profile, chip_spec, sweep, mode="static")
    _assert_workbench_ui_strings(wb_html)

    phase_map = advisor.workbench.build_phase_map_payload(profile, chip_spec, sweep)
    cells = _expect_list(phase_map["cells"])
    assert cells
    cell_dicts = [_expect_dict(raw_cell) for raw_cell in cells]
    for cell_dict in cell_dicts:
        assert {"core_ready_scope", "core_support", "core_blockers"} <= set(cell_dict)

    cell_small = next(
        cell
        for cell in cell_dicts
        if cell["tokens"] == QWEN_SMALL_BATCH and cell["context"] == QWEN_CONTEXT_4K
    )
    cell_high = next(
        cell
        for cell in cell_dicts
        if cell["tokens"] == QWEN_HIGH_TOKENS and cell["context"] == QWEN_CONTEXT_4K
    )
    assert cell_small["recommended_scope"] == "whole_step"
    assert cell_small["core_ready_scope"] == "whole_step"
    assert cell_small["core_support"] == "within_core_limits"
    assert cell_high["recommended_scope"] == "whole_step"
    assert cell_high["core_ready_scope"] == "per_op"
    assert cell_high["core_support"] == "outside_core_limits"

    matmul_entries, _ = _evaluate_sweep_workloads(
        profile,
        chip_spec,
        (
            (
                "Long Prefill (B=1, T=16384)",
                advisor.WorkloadSpec(
                    phase="prefill",
                    batch=1,
                    isl=QWEN_LONG_PREFILL_ISL,
                    osl=0,
                    tp=1,
                    ep=1,
                    pp=QWEN_PREFILL_PP_8,
                ),
            ),
        ),
        None,
    )
    prefill_entry = next(
        entry for entry in matmul_entries if entry.binding_unit == "matmul"
    )
    prefill_html = advisor.render_workbench_html(
        profile,
        chip_spec,
        dataclasses.replace(sweep, regimes=(prefill_entry,)),
        mode="static",
    )
    rendered_body = re.sub(
        r"<(style|script)\b[^>]*>.*?</\1>",
        "",
        prefill_html,
        flags=re.DOTALL | re.IGNORECASE,
    )
    assert "matmul" in rendered_body
    assert 'id="wb-kpi-bind">matmul<' in rendered_body
    assert "mxu" not in prefill_html.lower()
    prefill_seed_match = ADVISOR_DATA_RE.search(prefill_html)
    assert prefill_seed_match is not None
    assert "binding_unit_labels" not in json.loads(prefill_seed_match.group(1))

    empty_sweep = dataclasses.replace(sweep, regimes=())
    empty_html = advisor.render_workbench_html(profile, chip_spec, empty_sweep)
    empty_seed_match = ADVISOR_DATA_RE.search(empty_html)
    assert empty_seed_match is not None
    empty_default_rep = json.loads(empty_seed_match.group(1))["default_eval"]["report"]
    expected_tps = empty_default_rep["metrics"]["throughput_tok_s_per_chip"]["value"]
    assert f'id="wb-kpi-scope">{empty_default_rep["recommended_scope"]}<' in empty_html
    assert f'id="wb-kpi-tps">{expected_tps:.1f}<' in empty_html

    blocked_entry = next(
        entry
        for entry in sweep.regimes
        if entry.core_support == "outside_core_limits" and entry.core_blockers
    )
    outside_sweep = dataclasses.replace(sweep, regimes=(blocked_entry,))
    outside_html = advisor.render_workbench_html(profile, chip_spec, outside_sweep)
    expected_blockers = ", ".join(blocked_entry.core_blockers)
    assert f"Blocked: <code>{expected_blockers}</code>" in outside_html


def test_workbench_waterfall_bars_host_head_and_overlap() -> None:
    """Verify production 5-bar waterfall decomposition, host head, and overlap."""
    assert "compute_waterfall_bars" in advisor.workbench.__all__
    base_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=QWEN_SMALL_BATCH,
        context=QWEN_CONTEXT_4K,
        tp=QWEN_TP_EP_8,
        ep=QWEN_TP_EP_8,
    )
    base_report = advisor.advise("qwen3.5-397b", base_workload, "tpu7x")
    base_fastest = next(
        scope_est
        for scope_est in base_report.scopes
        if scope_est.scope == base_report.fastest_scope
    )
    base_per_op = next(
        scope_est for scope_est in base_report.scopes if scope_est.scope == "per_op"
    )
    base_bars = advisor.workbench.compute_waterfall_bars(base_report)
    assert base_bars.target_scope == base_report.fastest_scope
    assert base_bars.baseline_scope == "per_op"
    assert base_bars.overlap_delta != 0.0
    assert base_bars.compute_delta == round(
        base_fastest.compute_us - base_per_op.compute_us, ROUND_US_DECIMALS
    )
    assert base_bars.hbm_delta == round(
        base_fastest.hbm_us - base_per_op.hbm_us, ROUND_US_DECIMALS
    )
    assert base_bars.comm_delta == round(
        base_fastest.comm_us - base_per_op.comm_us, ROUND_US_DECIMALS
    )
    assert base_bars.net_delta == round(
        base_fastest.step_bound_us - base_per_op.step_bound_us, ROUND_US_DECIMALS
    )

    host_report = advisor.advise(
        "qwen3.5-397b",
        dataclasses.replace(
            base_workload,
            host_head_per_op_us=HOST_HEAD_PER_OP_US,
            host_head_fused_us=HOST_HEAD_FUSED_US,
            host_head_explicit=True,
        ),
        "tpu7x",
    )
    host_bars = advisor.workbench.compute_waterfall_bars(host_report)
    assert (
        host_bars.host_head_delta - base_bars.host_head_delta
        == HOST_HEAD_DELTA_EXPECTED_US
    )
    assert host_bars.net_delta - base_bars.net_delta == HOST_HEAD_DELTA_EXPECTED_US
    assert host_bars.compute_delta == base_bars.compute_delta
    assert host_bars.hbm_delta == base_bars.hbm_delta
    assert host_bars.comm_delta == base_bars.comm_delta

    calibrated_measurements = advisor.load_measurements(
        {
            "schema": "advisor.measurements.v1",
            "source": {"kind": "xplane", "file": "waterfall.xplane.pb"},
            "launch_gap_us": {"p50": 1.2, "p90": 1.5, "n": 20},
            "host_head_us": {
                "p50": CALIBRATED_HOST_HEAD_PER_OP_US,
                "p90": CALIBRATED_HOST_HEAD_PER_OP_US,
                "n": 20,
            },
        }
    )
    calibrated_report = advisor.advise(
        "qwen3.5-397b",
        base_workload,
        "tpu7x",
        measurements=calibrated_measurements,
    )
    calibrated_bars = advisor.workbench.compute_waterfall_bars(calibrated_report)
    assert calibrated_bars.host_head_delta != 0.0

    high_report = advisor.advise(
        "qwen3.5-397b",
        dataclasses.replace(base_workload, batch=QWEN_HIGH_TOKENS),
        "tpu7x",
    )
    compare_bars = advisor.workbench.compute_waterfall_bars(base_report, high_report)
    assert compare_bars.baseline_scope == high_report.fastest_scope

    for bars in (base_bars, host_bars, calibrated_bars, compare_bars):
        total = (
            bars.compute_delta
            + bars.hbm_delta
            + bars.comm_delta
            + bars.host_head_delta
            + bars.overlap_delta
        )
        assert abs(total - bars.net_delta) <= WATERFALL_RESIDUAL_TOL_US


def test_serve_flags_all_have_help() -> None:
    """Verify every `advisor serve` CLI flag exposes non-empty help text."""
    help_text = advisor.build_serve_arg_parser().format_help()
    usage_section = help_text.split("\n\n", 1)[0]
    _, _, options_tail = help_text.partition("\noptions:\n")
    assert options_tail
    usage_flags = {
        flag for flag in re.findall(r"--[a-z0-9-]+", usage_section) if flag != "--help"
    }
    assert usage_flags

    option_descriptions: dict[str, list[str]] = {}
    current_flags: list[str] = []
    for line in options_tail.splitlines():
        if line.startswith("  -"):
            spec_and_desc = re.split(r" {2,}", line.lstrip(), maxsplit=1)
            current_flags = re.findall(r"--[a-z0-9-]+", spec_and_desc[0])
            desc_text = spec_and_desc[1].strip() if len(spec_and_desc) > 1 else ""
            for flag in current_flags:
                option_descriptions[flag] = [desc_text] if desc_text else []
        elif current_flags and line.startswith("    ") and line.strip():
            for flag in current_flags:
                option_descriptions[flag].append(line.strip())
        else:
            current_flags = []

    missing_help = sorted(
        flag for flag in usage_flags if not option_descriptions.get(flag)
    )
    assert missing_help == []


def test_main_help_lists_serve_subcommand() -> None:
    """Verify main parser help output documents the `serve` subcommand."""
    help_text = advisor.build_parser().format_help()
    assert "serve" in help_text


@pytest.mark.parametrize(
    ("extra_flags", "expected_flag"),
    [
        pytest.param(["--batch", "4"], "--batch", id="batch"),
        pytest.param(
            ["--search-layer-groups"], "--search-layer-groups", id="search-layer-groups"
        ),
    ],
)
def test_workbench_html_alone_rejects_single_run_flags(
    extra_flags: list[str],
    expected_flag: str,
    tmp_path: Path,
) -> None:
    """Verify `--workbench-html` alone fails closed on single-run flags."""
    workbench_html = tmp_path / "blocked_single_run.html"
    with pytest.raises(
        errors.MegakernelConfigError,
        match=rf"--workbench-html.*{re.escape(expected_flag)}",
    ):
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--workbench-html",
                str(workbench_html),
                *extra_flags,
            ]
        )
    assert not workbench_html.exists()


def test_workbench_html_alone_rejects_unresolved(tmp_path: Path) -> None:
    """Verify `--workbench-html` alone rejects `--unresolved` without sweep."""
    workbench_html = tmp_path / "blocked_unresolved.html"
    with pytest.raises(errors.MegakernelConfigError, match=r"--unresolved"):
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--workbench-html",
                str(workbench_html),
                "--unresolved",
            ]
        )
    assert not workbench_html.exists()


@pytest.mark.parametrize(
    ("extra_flags", "expected_flag"),
    [
        pytest.param(["--port", "8123"], "--port", id="port-custom"),
        pytest.param(["--port", str(DEFAULT_SERVE_PORT)], "--port", id="port-default"),
        pytest.param(["--port", "-1"], "--port", id="port-negative"),
        pytest.param(["--no-browser"], "--no-browser", id="no-browser"),
        pytest.param(["--host", "localhost"], "--host", id="host-localhost"),
        pytest.param(["--host", DEFAULT_SERVE_HOST], "--host", id="host-default"),
        pytest.param(
            ["--host", f" {DEFAULT_SERVE_HOST} "], "--host", id="host-padded-default"
        ),
        pytest.param(["--host", "203.0.113.10"], "--host", id="host-public-ip"),
    ],
)
def test_serve_export_html_rejects_server_flags(
    extra_flags: list[str],
    expected_flag: str,
    tmp_path: Path,
) -> None:
    """Verify `serve --export-html` rejects server-only flags."""
    blocked_html = tmp_path / "blocked_serve_export.html"
    with pytest.raises(
        errors.MegakernelConfigError,
        match=rf"--export-html.*{re.escape(expected_flag)}",
    ):
        advisor.main(
            [
                "serve",
                "--model",
                "qwen3.5-397b",
                "--export-html",
                str(blocked_html),
                *extra_flags,
            ]
        )
    assert not blocked_html.exists()


def test_serve_export_html_succeeds_without_server_flags(tmp_path: Path) -> None:
    """Verify `serve --export-html` succeeds when server-only flags are omitted."""
    valid_html = tmp_path / "valid_serve_export.html"
    exit_code = advisor.main(
        [
            "serve",
            "--model",
            "qwen3.5-397b",
            "--export-html",
            str(valid_html),
        ]
    )
    assert exit_code == 0
    assert valid_html.is_file()


def test_workbench_html_alone_accepts_no_deployment_preset(tmp_path: Path) -> None:
    """Verify `--workbench-html` alone accepts `--no-deployment-preset`."""
    workbench_html = tmp_path / "workbench_no_preset.html"
    exit_code = advisor.main(
        [
            "--model",
            "qwen3.5-397b",
            "--workbench-html",
            str(workbench_html),
            "--no-deployment-preset",
        ]
    )
    assert exit_code == 0
    assert workbench_html.is_file()
    match = ADVISOR_DATA_RE.search(workbench_html.read_text(encoding="utf-8"))
    assert match is not None
    seed = json.loads(match.group(1).replace("<\\/", "</"))
    assert seed["mode"] == "static"


@pytest.mark.parametrize(
    ("model_slug", "label_prefix"),
    [
        pytest.param("qwen3.5-397b", "Mixed Decode+Prefill", id="qwen-mixed"),
        pytest.param("kimi-k3", "Mixed Decode+Prefill", id="kimi-mixed"),
        pytest.param("glm-5.2", "Mixed Decode+Prefill", id="glm-mixed"),
        pytest.param("kimi-k3", "Chunked Prefill", id="kimi-chunked-prefill"),
        pytest.param("kimi-k3", "Long Prefill", id="kimi-long-prefill"),
        pytest.param("kimi-k3", "Preset Prefill Window (W=512)", id="kimi-window-512"),
    ],
)
def test_serve_api_advise_roundtrips_serialized_regime_workloads(
    model_slug: str,
    label_prefix: str,
) -> None:
    """Verify `_workload_from_json` and `POST /api/advise` preserve regime fields."""
    sweep = advisor.advise_regimes(
        model_slug,
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(vmem_fit_headroom=True)
        ),
    )
    entry = next(
        regime for regime in sweep.regimes if regime.label.startswith(label_prefix)
    )
    parsed_workload = _workload_from_json(entry.workload)
    raw_groups = _expect_list(entry.workload["layer_groups"])
    assert parsed_workload.chunk_size == entry.workload["chunk_size"]
    assert parsed_workload.layer_groups == tuple(raw_groups)
    assert parsed_workload.moe_mode == entry.workload["moe_mode"]
    assert parsed_workload.moe_mode_explicit is entry.workload["moe_mode_explicit"]
    assert parsed_workload.vmem_fit_headroom is True
    assert parsed_workload.prefix_hit_rate == entry.workload["prefix_hit_rate"]
    assert parsed_workload.dispatch_regime == "auto"

    with _running_workbench_server(model_slug=model_slug) as (host, port):
        status, response_body = _post_json(host, port, "/api/advise", entry.workload)
        assert status == HTTP_STATUS_OK
        assert set(response_body) == {"report", "waterfall"}
        report = _expect_dict(response_body["report"])
        waterfall = _expect_dict(response_body["waterfall"])
        assert waterfall["target_scope"] == report["fastest_scope"]
        assert waterfall["baseline_scope"] == "per_op"
        assert report["recommended_scope"] == entry.recommended_scope
        assert report["active_tokens"] == entry.active_tokens
        scopes_list = _expect_list(report["scopes"])
        scope_dicts = [_expect_dict(item) for item in scopes_list]
        scope_match = next(
            scope_dict
            for scope_dict in scope_dicts
            if scope_dict["scope"] == entry.recommended_scope
        )
        assert scope_match["step_bound_us"] == entry.step_bound_us


def test_workbench_js_pin_regime_preserves_eval_and_threads_workload_fields() -> None:
    """Verify `wbPinRegime` avoids `requestAdvise` and threads all regime fields."""
    js_source = advisor.assets.load_workbench_js()
    pin_match = re.search(
        r"window\.wbPinRegime\s*=\s*\([^)]*\)\s*=>\s*\{(.*?)\n  \};",
        js_source,
        re.DOTALL,
    )
    assert pin_match is not None
    assert "requestAdvise" not in pin_match.group(1)

    sync_match = re.search(
        r"function syncFromRegime\([^)]*\)\s*\{(.*?)\n  \}",
        js_source,
        re.DOTALL,
    )
    assert sync_match is not None
    sync_body = sync_match.group(1)
    assert "w.phase === 'prefill' || w.phase === 'mixed'" in sync_body
    assert "w.dispatch_regime" in sync_body

    read_match = re.search(
        r"function readPayload\(\)\s*\{(.*?)\n  \}",
        js_source,
        re.DOTALL,
    )
    assert read_match is not None
    read_body = read_match.group(1)
    assert "phase === 'prefill' || phase === 'mixed'" in read_body
    for field_name in (
        "chunk_size",
        "layer_groups",
        "moe_mode",
        "moe_mode_explicit",
        "vmem_fit_headroom",
        "prefix_hit_rate",
        "dispatch_regime",
    ):
        assert field_name in read_body


def test_run_workbench_server_logs_bound_url_to_stderr(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `run_workbench_server` prints bound URL to stderr and not stdout."""

    def _stop_after_bind(server: ThreadingHTTPServer) -> None:
        """Verify ephemeral port binding before exiting `serve_forever` cleanly."""
        assert server.server_address[1] > 0
        raise KeyboardInterrupt

    monkeypatch.setattr(ThreadingHTTPServer, "serve_forever", _stop_after_bind)
    exit_code = advisor.run_workbench_server(
        model="qwen3.5-397b",
        chip="tpu7x",
        options=advisor.WorkbenchServerOptions(
            host="127.0.0.1",
            port=0,
            open_browser=False,
        ),
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert re.fullmatch(
        r"Megakernel advisor workbench listening at http://127\.0\.0\.1:\d+/\n",
        captured.err,
    )


def _send_raw_request(
    address: tuple[str, int],
    method: str,
    path: str,
    *,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
) -> tuple[int, str]:
    """Send an HTTP request with explicit headers and return `(status, body)`."""
    connect_host, port = address
    conn = http.client.HTTPConnection(connect_host, port, timeout=15.0)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8")
    finally:
        conn.close()


def test_serve_rejects_foreign_host_header_with_403() -> None:
    """Verify `GET` and `POST` refuse foreign `Host` headers with HTTP 403 JSON."""
    with _running_workbench_server(model_slug="qwen3.5-397b") as (host, port):
        get_status, get_body = _send_raw_request(
            (host, port),
            "GET",
            "/",
            headers={"Host": f"evil.attacker.example:{port}"},
        )
        assert get_status == HTTP_STATUS_FORBIDDEN
        assert "error" in json.loads(get_body)

        post_status, post_body = _send_raw_request(
            (host, port),
            "POST",
            "/api/advise",
            body=b'{"phase": "decode", "batch": 4}',
            headers={
                "Host": f"evil.attacker.example:{port}",
                "Content-Type": "application/json",
            },
        )
        assert post_status == HTTP_STATUS_FORBIDDEN
        assert "error" in json.loads(post_body)

        mismatch_status, mismatch_body = _send_raw_request(
            (host, port),
            "GET",
            "/",
            headers={"Host": f"localhost:{port}"},
        )
        assert mismatch_status == HTTP_STATUS_FORBIDDEN
        assert "error" in json.loads(mismatch_body)


def test_serve_rejects_foreign_origin_and_non_json_post_leaving_state_unchanged() -> (
    None
):
    """Verify foreign `Origin` (403) and non-JSON `POST` (415) do not mutate state."""
    cal_doc = {
        "schema": "vllm_torchtpu.megakernel.advisor.measurements.v1",
        "source": "trace:evil.json",
        "launch_overhead_us": 12.3,
    }
    cal_payload = json.dumps(
        {
            "filename": "evil.json",
            "content_base64": base64.b64encode(
                json.dumps(cal_doc).encode("utf-8")
            ).decode("ascii"),
        }
    ).encode("utf-8")
    with _running_workbench_server(model_slug="qwen3.5-397b") as (host, port):
        csrf_status, csrf_body = _send_raw_request(
            (host, port),
            "POST",
            "/api/calibrate",
            body=cal_payload,
            headers={
                "Host": f"{host}:{port}",
                "Origin": "https://evil.attacker.example",
                "Content-Type": "text/plain",
            },
        )
        assert csrf_status == HTTP_STATUS_FORBIDDEN
        assert "error" in json.loads(csrf_body)

        plain_status, plain_body = _send_raw_request(
            (host, port),
            "POST",
            "/api/calibrate",
            body=cal_payload,
            headers={
                "Host": f"{host}:{port}",
                "Content-Type": "text/plain",
            },
        )
        assert plain_status == HTTP_STATUS_UNSUPPORTED_MEDIA_TYPE
        assert "error" in json.loads(plain_body)

        adv_status, adv_body = _post_json(
            host,
            port,
            "/api/advise",
            {"phase": "decode", "batch": 8, "context": 4096},
        )
        assert adv_status == HTTP_STATUS_OK
        report = _expect_dict(adv_body["report"])
        metrics = _expect_dict(report["metrics"])
        launch_metric = _expect_dict(metrics["launch_gap_us"])
        assert launch_metric["tag"] != "MEASURED"


def test_serve_accepts_same_origin_requests_across_routes_and_loopback_hosts() -> None:
    """Verify same-origin `GET` and `POST` routes succeed across loopback hosts."""
    perfetto_bytes = json.dumps(_build_perfetto_trace(synthetic_default=True)).encode(
        "utf-8"
    )
    cal_payload = json.dumps(
        {
            "filename": "same_origin.json",
            "content_base64": base64.b64encode(perfetto_bytes).decode("ascii"),
        }
    ).encode("utf-8")

    with _running_workbench_server(model_slug="qwen3.5-397b") as (host, port):
        origin = f"http://{host}:{port}"
        for get_route in ("/", "/index.html"):
            get_status, html_text = _send_raw_request(
                (host, port),
                "GET",
                get_route,
                headers={"Host": f"{host}:{port}", "Origin": origin},
            )
            assert get_status == HTTP_STATUS_OK
            assert 'id="advisor-data"' in html_text

        for route, body in (
            ("/api/advise", b'{"phase": "decode", "batch": 8, "context": 4096}'),
            ("/api/phase_map", b'{"phase": "decode"}'),
            ("/api/calibrate", cal_payload),
        ):
            post_status, post_body = _send_raw_request(
                (host, port),
                "POST",
                route,
                body=body,
                headers={
                    "Host": f"{host}:{port}",
                    "Origin": origin,
                    "Content-Type": "application/json",
                },
            )
            assert post_status == HTTP_STATUS_OK
            assert "error" not in json.loads(post_body)

    localhost_server = advisor.create_workbench_server(
        model="qwen3.5-397b", chip="tpu7x", host="localhost", port=0
    )
    localhost_port = localhost_server.server_address[1]
    localhost_thread = threading.Thread(
        target=localhost_server.serve_forever, daemon=True
    )
    localhost_thread.start()
    try:
        local_status, _ = _send_raw_request(
            ("localhost", localhost_port),
            "GET",
            "/",
            headers={
                "Host": f"localhost:{localhost_port}",
                "Origin": f"http://localhost:{localhost_port}",
            },
        )
        assert local_status == HTTP_STATUS_OK
    finally:
        localhost_server.shutdown()
        localhost_server.server_close()
        localhost_thread.join(timeout=5.0)

    if _ipv6_loopback_available():
        v6_server = advisor.create_workbench_server(
            model="qwen3.5-397b", chip="tpu7x", host="::1", port=0
        )
        v6_port = v6_server.server_address[1]
        v6_thread = threading.Thread(target=v6_server.serve_forever, daemon=True)
        v6_thread.start()
        try:
            v6_status, _ = _send_raw_request(
                ("::1", v6_port),
                "POST",
                "/api/advise",
                body=b'{"phase": "decode", "batch": 4}',
                headers={
                    "Host": f"[::1]:{v6_port}",
                    "Origin": f"http://[::1]:{v6_port}",
                    "Content-Type": "application/json",
                },
            )
            assert v6_status == HTTP_STATUS_OK
        finally:
            v6_server.shutdown()
            v6_server.server_close()
            v6_thread.join(timeout=5.0)


def test_workbench_payload_single_pass_dynamic_vmem_fits_budget_on_presets() -> None:
    """Verify single-pass scopes keep static + dynamic VMEM within budget."""
    for chip_name in ("tpu7x", "v6e"):
        chip_spec = advisor.resolve_chip_spec(chip_name)
        for model_slug in sorted(advisor.MODEL_PRESETS):
            profile = advisor.resolve_model_profile(model_slug)
            sweep = advisor.advise_regimes(profile, chip_spec)
            for regime_entry in sweep.regimes:
                payload = advisor.workbench.evaluate_workbench_payload(
                    profile, regime_entry.workload, chip_spec
                )
                report = _expect_dict(payload["report"])
                budget_mib = float(cast("float", report["vmem_budget_mib"]))
                scopes_seq = cast("tuple[object, ...]", report["scopes"])
                assert type(scopes_seq) is tuple
                for raw_scope in scopes_seq:
                    scope_dict = _expect_dict(raw_scope)
                    assert "vmem_dynamic_mib" in scope_dict
                    if scope_dict["num_vmem_splits"] == 1:
                        static_mib = float(cast("float", scope_dict["vmem_static_mib"]))
                        dynamic_mib = float(
                            cast("float", scope_dict["vmem_dynamic_mib"])
                        )
                        assert static_mib + dynamic_mib <= budget_mib


def test_workbench_js_reads_scope_vmem_dynamic_mib_for_arena() -> None:
    """Verify `per_op` and tiled dynamic VMEM values and `renderArena` wiring."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    decode_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=512,
        tp=8,
        ep=8,
        dcp=4,
        vmem_fit_headroom=True,
    )
    decode_payload = advisor.workbench.evaluate_workbench_payload(
        profile, decode_workload, chip_spec
    )
    decode_report = _expect_dict(decode_payload["report"])
    decode_scopes = {
        str(scope_map["scope"]): scope_map
        for raw_item in cast("tuple[object, ...]", decode_report["scopes"])
        if (scope_map := _expect_dict(raw_item))
    }
    assert decode_scopes["per_op"]["vmem_dynamic_mib"] == pytest.approx(8.0)

    prefill_workload = advisor.WorkloadSpec(
        phase="prefill",
        batch=1,
        isl=4096,
        chunk_size=4096,
        tp=1,
        ep=1,
        pp=8,
        vmem_fit_headroom=True,
    )
    prefill_payload = advisor.workbench.evaluate_workbench_payload(
        profile, prefill_workload, chip_spec
    )
    prefill_report = _expect_dict(prefill_payload["report"])
    prefill_scopes = {
        str(scope_map["scope"]): scope_map
        for raw_item in cast("tuple[object, ...]", prefill_report["scopes"])
        if (scope_map := _expect_dict(raw_item))
    }
    assert prefill_scopes["per_op"]["vmem_dynamic_mib"] == pytest.approx(52.0)
    single_layer_static = float(
        cast("float", prefill_scopes["single_layer"]["vmem_static_mib"])
    )
    single_layer_dynamic = float(
        cast("float", prefill_scopes["single_layer"]["vmem_dynamic_mib"])
    )
    assert single_layer_static + single_layer_dynamic <= float(
        cast("float", prefill_report["vmem_budget_mib"])
    )

    js_source = advisor.assets.load_workbench_js()
    arena_match = re.search(
        r"function renderArena\([^)]*\)\s*\{(.*?)\n  \}",
        js_source,
        re.DOTALL,
    )
    assert arena_match is not None
    arena_body = arena_match.group(1)
    assert "sc.vmem_dynamic_mib" in arena_body
    assert "per_token_vmem_bytes" not in arena_body


def test_phase_map_cell_parameters_reproduce_active_tokens_and_scope() -> None:
    """Verify stored phase-map cell parameters reproduce tokens and verdict scope."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(profile, chip_spec)
    configs = (
        advisor.WorkloadSpec(phase="decode", tp=4, ep=8, dp=2),
        advisor.WorkloadSpec(phase="verify", tp=4, ep=8, dp=2, spec_tokens=3),
        advisor.WorkloadSpec(phase="prefill", tp=4, ep=8, dp=2, pcp=2),
        advisor.WorkloadSpec(phase="mixed", tp=4, ep=8, dp=2, pcp=2),
    )
    for base_workload in configs:
        phase_map = advisor.workbench.build_phase_map_payload(
            profile,
            chip_spec,
            sweep,
            options=advisor.workbench.PhaseMapOptions(
                phase=base_workload.phase,
                base_workload=base_workload,
            ),
        )
        for raw_cell in _expect_list(phase_map["cells"]):
            cell_dict = _expect_dict(raw_cell)
            cell_workload = dataclasses.replace(
                base_workload,
                batch=int(cast("int", cell_dict["batch"])),
                isl=int(cast("int", cell_dict["isl"])),
                context=int(cast("int", cell_dict["context"])),
                chunk_size=int(cast("int", cell_dict["chunk_size"])),
                spec_tokens=int(cast("int", cell_dict["spec_tokens"])),
            )
            direct_report = advisor.advise(profile, cell_workload, chip_spec)
            assert direct_report.active_tokens == cell_dict["active_tokens"]
            assert direct_report.recommended_scope == cell_dict["recommended_scope"]


def test_workbench_js_phase_cell_click_loads_cell_workload_parameters() -> None:
    """Verify `wbSelectPhaseCell` consumes stored cell workload parameters."""
    js_source = advisor.assets.load_workbench_js()
    click_match = re.search(
        r"window\.wbSelectPhaseCell\s*=\s*\([^)]*\)\s*=>\s*\{(.*?)\n  \};",
        js_source,
        re.DOTALL,
    )
    assert click_match is not None
    click_body = click_match.group(1)
    for field_name in (
        "S.phaseMap",
        "cell.batch",
        "cell.isl",
        "cell.chunk_size",
        "cell.spec_tokens",
        "S.phaseMapRequest",
    ):
        assert field_name in click_body
    assert "S.phaseMapRequest = payload" in js_source
