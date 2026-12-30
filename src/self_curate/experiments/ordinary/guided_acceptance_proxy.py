"""Transparent loopback recorder in front of the owned vLLM service.

The proxy never generates or rewrites a model response.  It forwards the
exact HTTP request to the local upstream started by the acceptance entry and
persists the actual request/response bytes, timings, finish reason, usage and
classification as evidence.  Upstream calls explicitly bypass environment
proxies for program-owned loopback traffic, are bounded by the active
global/case deadline, receive atomic request sequence numbers at request
start, and never turn a recording failure into a fake successful record.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from uuid import uuid4

from self_curate.experiments.ordinary.common import digest, write
from self_curate.agents.response_validation import (
    classify_response_payload, execution_response, validate_real_response_payload,
)


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _safe_json_bytes(body):
    if not body:
        return None
    try:
        return json.loads(body.decode("utf-8"))
    except Exception:
        return None


def _parse_json_body(body):
    if body is None or len(body) == 0:
        return None, "empty_response_body"
    try:
        return json.loads(body.decode("utf-8")), None
    except UnicodeDecodeError as exc:
        return None, "response_not_utf8: " + str(exc)[:200]
    except json.JSONDecodeError as exc:
        return None, ("response_incomplete_or_invalid_json: "
                      + str(exc)[:240])


def _loopback_host(host):
    return host in ("127.0.0.1", "localhost", "::1")


def direct_urlopen(request_or_url, timeout, *, data=None, headers=None,
                   method=None):
    """Open a program-owned loopback request without environment proxies."""
    parsed = urllib.parse.urlparse(
        request_or_url.full_url if isinstance(request_or_url, urllib.request.Request)
        else str(request_or_url))
    if parsed.scheme == "http" and _loopback_host(parsed.hostname):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    else:
        opener = urllib.request.build_opener()
    if isinstance(request_or_url, urllib.request.Request):
        request = request_or_url
    else:
        request = urllib.request.Request(
            str(request_or_url), data=data, headers=headers or {}, method=method)
    return opener.open(request, timeout=timeout)


def _summarize_request(payload):
    if not isinstance(payload, dict):
        return {}
    tools = payload.get("tools") or []
    names = []
    if isinstance(tools, list):
        for item in tools:
            if isinstance(item, dict):
                fn = item.get("function") if isinstance(item.get("function"), dict) else item
                if isinstance(fn, dict) and fn.get("name"):
                    names.append(str(fn["name"]))
    guided = None
    messages = payload.get("messages") or []
    if isinstance(messages, list):
        for message in reversed(messages):
            if not isinstance(message, dict) or message.get("role") != "user":
                continue
            content = message.get("content")
            if not isinstance(content, str):
                continue
            try:
                value = json.loads(content)
            except Exception:
                continue
            if isinstance(value, dict) and isinstance(value.get("current_step"), dict):
                action = value.get("tool_call") or {}
                required = action.get("required_call") or {}
                guided = dict(value["current_step"])
                guided.update(form_id=value.get("form_id"), card_hash=value.get("card_hash"),
                              allowed_actions=action.get("allowed_calls"),
                              remaining_operator_lookups=(action.get("lookup_contract") or {}).get("lookups_left", 0),
                              tool=required.get("tool") or action.get("required_tool"),
                              arguments=required.get("arguments"))
                break
            if isinstance(value, dict) and isinstance(value.get("guided_step"), dict):
                guided = value["guided_step"]
                break
    tool_choice = payload.get("tool_choice")
    forced_tool = None
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            forced_tool = fn["name"]
    return {
        "model": payload.get("model"),
        "messages_count": len(messages) if isinstance(messages, list) else None,
        "tools": names,
        "tool_choice": tool_choice,
        "forced_tool": forced_tool,
        "parallel_tool_calls": payload.get("parallel_tool_calls"),
        "temperature": payload.get("temperature"),
        "max_tokens": payload.get("max_tokens"),
        "chat_template_kwargs": payload.get("chat_template_kwargs"),
        "guided_step": ({key: guided.get(key) for key in (
            "schema_version", "protocol", "mode", "stage", "step", "state",
            "allowed_actions", "remaining_operator_lookups", "tool", "arguments",
            "form_id", "form_schema_hash", "substep", "card_hash")
            if key in guided} if guided else None),
    }


def _summarize_response(payload, status, *, parse_error=None):
    summary = {"status": status}
    if parse_error:
        summary["parse_error"] = parse_error
    if not isinstance(payload, dict):
        summary["parse_error"] = parse_error or summary.get("parse_error") or "payload_not_object"
        return summary
    choices = payload.get("choices")
    usage = payload.get("usage")
    if isinstance(usage, dict):
        summary["usage"] = {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
        }
    else:
        summary["usage"] = None
    if isinstance(choices, list) and choices:
        first = choices[0] if isinstance(choices[0], dict) else {}
        message = first.get("message") if isinstance(first.get("message"), dict) else {}
        calls = message.get("tool_calls") if isinstance(message.get("tool_calls"), list) else []
        tool_calls = []
        for call in calls:
            if not isinstance(call, dict):
                tool_calls.append({"invalid_tool_call_entry": True})
                continue
            fn = call.get("function") if isinstance(call.get("function"), dict) else {}
            raw_args = fn.get("arguments")
            parsed_args = None
            args_valid_json = False
            if isinstance(raw_args, str):
                try:
                    parsed_args = json.loads(raw_args)
                    args_valid_json = isinstance(parsed_args, dict)
                except Exception:
                    parsed_args = None
            tool_calls.append({
                "id": call.get("id"),
                "type": call.get("type"),
                "name": fn.get("name"),
                "arguments_chars": len(raw_args) if isinstance(raw_args, str) else None,
                "arguments_json_object": args_valid_json,
                "arguments": parsed_args if args_valid_json else None,
            })
        content = message.get("content")
        summary.update({
            "finish_reason": first.get("finish_reason"),
            "choice_count": len(choices),
            "tool_call_count": len(tool_calls),
            "tool_calls": tool_calls,
            "content_chars": len(content) if isinstance(content, str) else None,
            "has_content": bool(isinstance(content, str) and content.strip()),
            "message_present": bool(message),
            "model": payload.get("model"),
            "object": payload.get("object"),
        })
    else:
        summary["choice_count"] = len(choices) if isinstance(choices, list) else None
        summary["error"] = payload.get("error")
    return summary


class RecordingProxy:
    """Forward-only recorder.  It never synthesizes a model response."""

    def __init__(self, upstream_base, output, *, host="127.0.0.1", port=0,
                 timeout_seconds=None, deadline=None, join_timeout=5.0):
        parsed = urllib.parse.urlparse(str(upstream_base))
        if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost"):
            raise ValueError("Recording proxy upstream must be a local loopback HTTP endpoint")
        if parsed.path not in ("", "/"):
            raise ValueError("Recording proxy upstream must be an origin")
        self.upstream_origin = f"http://{parsed.hostname}:{parsed.port}" if parsed.port else "http://127.0.0.1"
        self.output = Path(output)
        self.requests_dir = self.output / "requests"
        self.requests_dir.mkdir(parents=True, exist_ok=True)
        self.host = host
        self.port = int(port)
        self.default_timeout = (600.0 if timeout_seconds is None
                                else float(timeout_seconds))
        if not math.isfinite(self.default_timeout) or self.default_timeout <= 0:
            raise ValueError("Recording proxy timeout must be positive")
        self._deadline = None if deadline is None else float(deadline)
        if self._deadline is not None and not math.isfinite(self._deadline):
            raise ValueError("Recording proxy deadline must be finite or None")
        self.join_timeout = float(join_timeout)
        self._lock = threading.RLock()
        self._next_seq = 0
        self._completion_seq = 0
        self.records = []
        self._active = {}
        self._handler_threads = set()
        self._server = None
        self._thread = None
        self._closed = False
        self._stopped = False
        self.endpoint = None
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def set_deadline(self, deadline):
        if deadline is not None and not math.isfinite(float(deadline)):
            raise ValueError("Recording proxy deadline must be finite or None")
        with self._lock:
            self._deadline = None if deadline is None else float(deadline)

    def current_deadline(self):
        with self._lock:
            return self._deadline

    def start(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                return

            def _handle(self, method):
                started_wall = time.perf_counter()
                started_utc = _utc_now()
                with outer._lock:
                    outer._next_seq += 1
                    seq = outer._next_seq
                    deadline = outer._deadline
                    outer._active[seq] = {
                        "seq": seq, "method": method, "path": self.path,
                        "started_wall": started_wall, "started_utc": started_utc,
                        "thread": threading.current_thread().name,
                    }
                    outer._handler_threads.add(threading.current_thread())
                upstream_dispatched = False
                upstream_timeout = None
                upstream_error = None
                client_write_ok = None
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    body = self.rfile.read(length) if length else b""
                    headers = {}
                    for name in ("Content-Type", "Accept", "Authorization"):
                        value = self.headers.get(name)
                        if value is not None:
                            headers[name] = value
                    url = outer.upstream_origin + self.path
                    upstream_request = urllib.request.Request(
                        url, data=body if method in ("POST", "PUT", "PATCH") else None,
                        headers=headers, method=method)
                    status = 502
                    response_headers = {}
                    response_body = b""
                    response_parse_error = None
                    now = time.monotonic()
                    if deadline is not None:
                        remaining = deadline - now
                        if remaining <= 0:
                            upstream_error = ("acceptance_proxy_deadline_exhausted: "
                                              "no upstream request dispatched")
                            status = 504
                            response_body = json.dumps({
                                "error": {
                                    "message": "Acceptance recording proxy deadline exhausted before upstream dispatch",
                                    "type": "acceptance_proxy_deadline_exhausted",
                                }}, ensure_ascii=False).encode("utf-8")
                        else:
                            upstream_timeout = min(outer.default_timeout, remaining)
                    else:
                        upstream_timeout = outer.default_timeout
                    if upstream_timeout is not None:
                        upstream_dispatched = True
                        try:
                            with outer._opener.open(
                                    upstream_request, timeout=upstream_timeout) as response:
                                status = response.status
                                response_body = response.read()
                                response_headers = {k: v for k, v in response.headers.items()}
                        except urllib.error.HTTPError as exc:
                            status = exc.code
                            response_body = exc.read()
                            response_headers = {k: v for k, v in (exc.headers or {}).items()}
                        except (socket.timeout, TimeoutError) as exc:
                            status = 504
                            upstream_error = ("acceptance_proxy_timeout: "
                                              + type(exc).__name__ + ": " + str(exc)[:300])
                            response_body = json.dumps({
                                "error": {"message": upstream_error,
                                          "type": "acceptance_proxy_timeout"}},
                                ensure_ascii=False).encode("utf-8")
                        except urllib.error.URLError as exc:
                            reason = getattr(exc, "reason", None)
                            if isinstance(reason, (socket.timeout, TimeoutError)) or \
                                    "timed out" in str(reason).lower():
                                status = 504
                                upstream_error = ("acceptance_proxy_timeout: "
                                                  + type(exc).__name__ + ": "
                                                  + str(exc)[:300])
                            else:
                                status = 502
                                upstream_error = ("acceptance_proxy_upstream_error: "
                                                  + type(exc).__name__ + ": "
                                                  + str(exc)[:300])
                            response_body = json.dumps({
                                "error": {"message": upstream_error,
                                          "type": ("acceptance_proxy_timeout"
                                                   if status == 504
                                                   else "acceptance_proxy_upstream_error")}},
                                ensure_ascii=False).encode("utf-8")
                        except Exception as exc:
                            status = 502
                            upstream_error = ("acceptance_proxy_upstream_error: "
                                              + type(exc).__name__ + ": " + str(exc)[:300])
                            response_body = json.dumps({
                                "error": {"message": upstream_error,
                                          "type": "acceptance_proxy_upstream_error"}},
                                ensure_ascii=False).encode("utf-8")
                    elapsed = time.perf_counter() - started_wall
                    request_payload, _ = _parse_json_body(body)
                    response_payload, parse_error = _parse_json_body(response_body)
                    response_parse_error = parse_error
                    path = urllib.parse.urlparse(self.path).path
                    request_summary = _summarize_request(request_payload)
                    forced_tool = request_summary.get("forced_tool")
                    classification = classify_response_payload(
                        response_payload, status, forced_tool=forced_tool,
                        parallel_tool_calls=request_summary.get("parallel_tool_calls"),
                        raw_body=response_body, json_error=response_parse_error,
                        request_tools=(request_payload or {}).get("tools")
                        if isinstance(request_payload, dict) else None)
                    response_summary = _summarize_response(
                        execution_response(response_payload, classification),
                        status, parse_error=response_parse_error)
                    file_path = outer.requests_dir / f"{seq:04d}-{uuid4().hex[:8]}.json"
                    record = {
                        "schema": "ordinary-guided-acceptance-http-record-v1",
                        "seq": seq,
                        "completion_seq": None,
                        "time_utc": started_utc,
                        "elapsed_seconds": round(elapsed, 6),
                        "method": method,
                        "path": path,
                        "upstream_url": url,
                        "upstream_dispatched": upstream_dispatched,
                        "upstream_timeout_seconds": (None if upstream_timeout is None
                                                     else round(upstream_timeout, 6)),
                        "deadline_seconds_remaining": (None if deadline is None
                                                       else round(max(0.0, deadline - now), 6)),
                        "request_headers": sorted(headers),
                        "request_sha256": digest(request_payload) if request_payload is not None else None,
                        "request_summary": request_summary,
                        "response_status": status,
                        "response_sha256": digest(response_payload) if response_payload is not None else None,
                        "response_summary": response_summary,
                        "response_parse_error": response_parse_error,
                        "response_classification": classification,
                        "upstream_error": upstream_error,
                        "persisted": False,
                        "recording_error": None,
                        "client_write_ok": None,
                        "evidence_file": str(file_path.resolve()),
                    }
                    full = {
                        **record,
                        "request_body": request_payload if request_payload is not None
                        else body.decode("utf-8", errors="replace")[:200000],
                        "response_body": response_payload if response_payload is not None
                        else response_body.decode("utf-8", errors="replace")[:200000],
                        "response_headers": response_headers,
                    }
                    try:
                        write(file_path, full)
                        record["persisted"] = True
                    except Exception as exc:
                        record["recording_error"] = type(exc).__name__ + ": " + str(exc)[:600]
                    with outer._lock:
                        outer._completion_seq += 1
                        record["completion_seq"] = outer._completion_seq
                        outer.records.append(record)
                        outer._active.pop(seq, None)
                    content_type = response_headers.get("Content-Type") or (
                        "application/json" if response_payload is not None
                        else "application/octet-stream")
                    try:
                        self.send_response(status)
                        self.send_header("Content-Type", content_type)
                        self.send_header("Content-Length", str(len(response_body)))
                        if path.startswith("/v1/chat/completions"):
                            self.send_header("Connection", "close")
                        self.end_headers()
                        if method != "HEAD":
                            self.wfile.write(response_body)
                        client_write_ok = True
                    except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                        client_write_ok = False
                        with outer._lock:
                            record["client_write_ok"] = False
                            record["client_aborted"] = True
                            record["client_abort_error"] = type(exc).__name__
                        if record.get("persisted"):
                            try:
                                write(file_path, {**full, "client_write_ok": False,
                                                  "client_aborted": True,
                                                  "client_abort_error": type(exc).__name__})
                            except Exception:
                                pass
                    else:
                        with outer._lock:
                            record["client_write_ok"] = bool(client_write_ok)
                        if record.get("persisted"):
                            try:
                                write(file_path, {**full, "client_write_ok": True})
                            except Exception:
                                pass
                    try:
                        self.close_connection = True
                    except Exception:
                        pass
                finally:
                    with outer._lock:
                        outer._active.pop(seq, None)
                        outer._handler_threads.discard(threading.current_thread())

            def do_POST(self):
                self._handle("POST")

            def do_GET(self):
                self._handle("GET")

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self._server.daemon_threads = True
        self.port = int(self._server.server_address[1])
        self.endpoint = f"http://{self.host}:{self.port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        name="guided-acceptance-recording-proxy",
                                        daemon=True)
        self._thread.start()
        return self

    def snapshot(self):
        with self._lock:
            records = sorted(deepcopy(self.records), key=lambda row: row["seq"])
            active = deepcopy(list(self._active.values()))
            allocated_count = self._next_seq
            completed_count = len(self.records)
        return {
            "endpoint": self.endpoint,
            "upstream_origin": self.upstream_origin,
            "request_count": allocated_count,
            "allocated_count": allocated_count,
            "completed_count": completed_count,
            "active_count": len(active),
            "active_requests": active,
            "chat_completion_count": sum(
                1 for row in records if row["path"] == "/v1/chat/completions"),
            "allocated_chat_completion_count": (
                sum(1 for row in records if row["path"] == "/v1/chat/completions")
                + sum(1 for row in active
                      if urllib.parse.urlparse(row["path"]).path == "/v1/chat/completions")),
            "non_persisted_records": [
                row["seq"] for row in records if not row.get("persisted")],
            "records": records,
        }

    def range_since(self, start_seq):
        with self._lock:
            rows = [row for row in self.records if row["seq"] > int(start_seq)]
            return deepcopy(sorted(rows, key=lambda row: row["seq"]))

    def stop(self):
        if self._closed:
            return
        self._closed = True
        self._stopped = True
        if self._server is not None:
            try:
                self._server.shutdown()
            except Exception:
                pass
            try:
                self._server.server_close()
            except Exception:
                pass
        # Bound how long we wait for already-dispatched handlers.
        join_deadline = time.monotonic() + max(0.0, self.join_timeout)
        with self._lock:
            threads = list(self._handler_threads)
        for thread in threads:
            remaining = join_deadline - time.monotonic()
            if remaining <= 0:
                break
            thread.join(timeout=remaining)
        with self._lock:
            in_flight_at_stop = deepcopy(list(self._active.values()))
            for row in self.records:
                if row.get("seq") in {x["seq"] for x in in_flight_at_stop}:
                    row.setdefault("in_flight_at_stop", True)
            # An active request at stop is not known to have produced usage;
            # record it as an explicit unknown-cost boundary, not zero.
            for row in in_flight_at_stop:
                row["usage_known"] = False
                row["cost_at_stop"] = "unknown"
                row["counted_against_evidence"] = True
        if self._thread is not None:
            self._thread.join(timeout=10)
        summary = self.snapshot()
        summary["in_flight_at_stop"] = in_flight_at_stop
        summary["stopped_utc"] = _utc_now()
        summary["join_timeout_seconds"] = self.join_timeout
        try:
            write(self.output / "summary.json", {
                "schema": "ordinary-guided-acceptance-http-summary-v1",
                **{k: v for k, v in summary.items() if k != "records"},
                "records": summary["records"],
            })
        except Exception as exc:
            summary["summary_write_error"] = type(exc).__name__ + ": " + str(exc)[:400]
        return summary
