"""Output-only progress, ETA and activity reporting for ordinary framework runs.

The module deliberately owns no filtering, scoring, training or recovery logic.
It reuses the existing run directory, cost receipts and recovery state.  All
hooks are safe no-ops when no observer is installed in the current context.

Terminal output and the persistent text log are intentionally separated:
terminal TTY output may use dynamic progress bars, while the file log contains
only timestamped plain text without carriage returns, ANSI escapes or other
control characters.  Non-TTY streams (for example ``| tee`` or redirected
files) receive throttled plain-text progress lines and are flushed promptly.
"""
from __future__ import annotations

import contextvars
import math
import os
import re
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_HEARTBEAT_SECONDS = 30.0
DEFAULT_SUMMARY_INTERVAL = 30.0
DEFAULT_TERMINAL_INTERVAL_TTY = 0.1
DEFAULT_TERMINAL_INTERVAL_PLAIN = 2.0
DEFAULT_ETA_MIN_SAMPLES = 2

_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_CURRENT = contextvars.ContextVar("self_curate_observer", default=None)
_ROLE_TRACE = contextvars.ContextVar("self_curate_role_trace", default=None)


def _env_float(name, default):
    value = os.environ.get(name)
    if value in (None, ""):
        return float(default)
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) and parsed >= 0 else float(default)
    except (TypeError, ValueError):
        return float(default)


def _plain(value):
    """Return one log/terminal-safe line: no control characters or escapes."""
    text = str(value).replace("\r", " ").replace("\n", " ")
    text = _ANSI_RE.sub("", text)
    text = _CONTROL_RE.sub(" ", text)
    return text


def _utc_stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z")


def format_duration(seconds):
    if seconds is None or not math.isfinite(seconds):
        return "估算中"
    seconds = max(0.0, float(seconds))
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _format_number(value, digits=4):
    if value is None:
        return "无"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return _plain(value)
    if not math.isfinite(number):
        return "无"
    return f"{number:.{digits}f}"


class RoleTrace:
    """Mutable per-role-call detail shared with the model client."""

    def __init__(self, role, task):
        self.role = role
        self.task = task
        self.tools = []
        self.tool_calls = 0
        self.model_calls = 0
        self.http_calls = 0

    def add_tool(self, name):
        if name and name not in self.tools:
            self.tools.append(str(name))
        self.tool_calls += 1

    def add_model_call(self):
        self.model_calls += 1

    def add_http_call(self):
        self.http_calls += 1
        self.model_calls += 1

    def snapshot(self):
        return {"tools": tuple(self.tools), "tool_calls": int(self.tool_calls),
                "model_calls": int(self.model_calls),
                "http_calls": int(self.http_calls)}


def current_role_trace():
    return _ROLE_TRACE.get()


@contextmanager
def role_trace(role, task):
    trace = RoleTrace(role, task)
    token = _ROLE_TRACE.set(trace)
    try:
        yield trace
    finally:
        _ROLE_TRACE.reset(token)


class ProgressTask:
    """Thread-safe completion counter with actual-speed ETA and rendering."""

    def __init__(self, observer, name, total=None, *, unit="项", skipped=0,
                 detail=None):
        self.observer = observer
        self.name = str(name)
        self.unit = str(unit or "项")
        self.detail = detail
        self.started = observer._clock()
        self.last_change = self.started
        total_value = None if total is None else max(0, int(total))
        skipped_value = max(0, int(skipped or 0))
        if total_value is not None:
            skipped_value = min(skipped_value, total_value)
        self.total = total_value
        self.skipped = skipped_value
        self.processed = skipped_value
        self.executed = 0
        self.failed = 0
        self.completed = 0
        self.closed = False
        self._last_terminal = 0.0

    @property
    def remaining(self):
        if self.total is None:
            return None
        return max(0, self.total - self.processed)

    def _notify_update(self):
        try:
            self._touch()
        except Exception as exc:
            _diagnose_observer(self.observer, "progress-update", exc)
        try:
            self.observer._task_updated(self, final=False)
        except Exception as exc:
            _diagnose_observer(self.observer, "progress-update", exc)

    def set_total(self, total):
        with self.observer._lock:
            if total is not None:
                value = max(0, int(total))
                if self.processed > value:
                    # Keep a consistent denominator if startup reported fewer
                    # estimated steps than actual native progress.
                    value = self.processed
                self.total = value
            self._notify_update()
        return self

    def advance(self, n=1, status="completed", detail=None):
        count = max(0, int(n))
        with self.observer._lock:
            if self.closed or count == 0:
                return self
            if status == "skipped":
                self.skipped += count
                self.processed += count
            elif status == "failed":
                self.failed += count
                self.processed += count
                self.executed += count
            else:
                self.completed += count
                self.processed += count
                self.executed += count
            if self.total is not None and self.processed > self.total:
                self.total = self.processed
            if detail is not None:
                self.detail = detail
            self._notify_update()
        return self

    def advance_to(self, processed, *, failed=0, detail=None, status=None):
        """Advance monotonically to an absolute processed count."""
        target = max(0, int(processed))
        with self.observer._lock:
            if self.closed or target <= self.processed:
                if detail is not None:
                    self.detail = detail
                return self
            delta = target - self.processed
            if status == "skipped":
                self.skipped += delta
                self.processed += delta
            else:
                self.completed += delta
                self.processed += delta
                self.executed += delta
                if failed:
                    self.failed = max(self.failed, int(failed))
            if self.total is not None and self.processed > self.total:
                self.total = self.processed
            if detail is not None:
                self.detail = detail
            self._notify_update()
        return self

    def _touch(self):
        now = self.observer._clock()
        self.last_change = now
        self.observer._last_progress_change = now

    def eta(self):
        now = self.observer._clock()
        if self.total is None:
            return None
        if self.remaining == 0:
            return 0.0
        if self.executed < self.observer.eta_min_samples:
            return None
        elapsed = now - self.started
        if elapsed <= 0:
            return None
        rate = self.executed / elapsed
        if rate <= 0 or not math.isfinite(rate):
            return None
        return float(self.remaining) / rate

    def rate(self):
        if self.executed <= 0:
            return None
        elapsed = self.observer._clock() - self.started
        if elapsed <= 0:
            return None
        value = self.executed / elapsed
        return value if math.isfinite(value) and value > 0 else None

    def progress_bar(self, width=20):
        if not self.total:
            return "[" + ("." * width) + "]"
        ratio = max(0.0, min(1.0, float(self.processed) / float(self.total)))
        filled = min(width, int(round(ratio * width)))
        return "[" + ("█" * filled) + ("░" * (width - filled)) + "]"

    def counter_text(self):
        total = "?" if self.total is None else str(self.total)
        text = f"{self.processed}/{total}"
        extras = []
        if self.skipped:
            extras.append(f"跳过={self.skipped}")
        if self.failed:
            extras.append(f"失败={self.failed}")
        if extras:
            text += " (" + ",".join(extras) + ")"
        return text

    def render(self):
        now = self.observer._clock()
        elapsed = max(0.0, now - self.started)
        percent = (f"{100.0 * self.processed / self.total:5.1f}%"
                   if self.total else "  估算中" if self.total is None else "  0.0%")
        rate = self.rate()
        speed = ("估算中" if rate is None else
                 f"{rate:.2f}{self.unit}/s")
        eta = self.eta()
        eta_text = "估算中" if eta is None else format_duration(eta)
        text = (f"{self.name} {self.progress_bar()} {self.counter_text()} "
                f"{percent} | 耗时={format_duration(elapsed)} | 速度={speed} "
                f"| 阶段 ETA={eta_text}")
        if self.detail:
            text += f" | {self.detail}"
        return text

    def finish(self, status="completed", detail=None):
        with self.observer._lock:
            if self.closed:
                return self
            if detail is not None:
                self.detail = detail
            if status == "failed" and self.failed == 0:
                self.failed = 1
            self.closed = True
            try:
                self.observer._task_finished(self, status=status)
            except Exception as exc:
                _diagnose_observer(self.observer, "progress-finish", exc)
                self.observer._task_stack = [key for key in self.observer._task_stack
                                             if key != id(self)]
                self.observer._tasks.pop(id(self), None)
        return self


class NullTask:
    def advance(self, *args, **kwargs):
        return self

    def advance_to(self, *args, **kwargs):
        return self

    def set_total(self, *args, **kwargs):
        return self

    def finish(self, *args, **kwargs):
        return self

    def eta(self):
        return None

    def rate(self):
        return None

    def render(self):
        return ""


class RunObserver:
    """Render progress to a terminal and a control-free timestamped text log."""

    def __init__(self, output, *, stream=None, log_name="progress.log",
                 heartbeat_seconds=None, summary_interval=None,
                 terminal_interval=None, eta_min_samples=None,
                 enable_heartbeat=True, clock=None):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output / log_name
        self.stream = stream if stream is not None else sys.stdout
        self._clock = clock or time.monotonic
        self._lock = threading.RLock()
        self.heartbeat_seconds = float(
            heartbeat_seconds if heartbeat_seconds is not None else
            _env_float("SELF_CURATE_PROGRESS_HEARTBEAT", DEFAULT_HEARTBEAT_SECONDS))
        self.summary_interval = float(
            summary_interval if summary_interval is not None else
            _env_float("SELF_CURATE_PROGRESS_SUMMARY", DEFAULT_SUMMARY_INTERVAL))
        tty_method = getattr(self.stream, "isatty", None)
        try:
            self.is_tty = bool(tty_method and tty_method())
        except Exception:
            self.is_tty = False
        if terminal_interval is not None:
            self.terminal_interval = float(terminal_interval)
        elif self.is_tty:
            self.terminal_interval = DEFAULT_TERMINAL_INTERVAL_TTY
        else:
            self.terminal_interval = DEFAULT_TERMINAL_INTERVAL_PLAIN
        self.eta_min_samples = int(
            eta_min_samples if eta_min_samples is not None else
            _env_float("SELF_CURATE_PROGRESS_ETA_MIN_SAMPLES",
                       DEFAULT_ETA_MIN_SAMPLES))
        self.output.mkdir(parents=True, exist_ok=True)
        self._log_stream = self.log_path.open("a", encoding="utf-8", newline="\n")
        self.started = self._clock()
        self._last_progress_change = self.started
        self._last_heartbeat = self.started
        self._last_summary_log = self.started
        self._dynamic_active = False
        self._diagnostic_logged = False
        self._tasks = {}
        self._task_stack = []
        self._last_terminal_by_task = {}
        self._stage_stack = []
        self.current_stage = None
        self.outer_round = 0
        self.outer_rounds = 0
        self.inner_attempt = 0
        self.inner_attempts = 0
        self._round_started = None
        self._round_durations = []
        self._completed_round_number = 0
        self._active_roles = {}
        self._closed = False
        self._stop = threading.Event()
        self._heartbeat_thread = None
        if enable_heartbeat and self.heartbeat_seconds > 0:
            self._heartbeat_thread = threading.Thread(
                target=self._heartbeat_loop, name="self-curate-progress-heartbeat",
                daemon=True)
            self._heartbeat_thread.start()

    # -- log/terminal primitives -------------------------------------------------
    def _diagnose_output_failure(self, component, exc):
        """Record at most one diagnostic while never recursing into display code."""
        with self._lock:
            if getattr(self, "_diagnostic_logged", False):
                return
            self._diagnostic_logged = True
        detail = (f"观测输出降级 组件={component} "
                  f"错误={type(exc).__name__}: {str(exc)[:200]}；"
                  "后续仅保留主流程写入，不阻塞执行")
        try:
            stream = getattr(self, "_log_stream", None)
            if stream is not None and not getattr(stream, "closed", False):
                stream.write(f"[{_utc_stamp()}] [观测降级] {_plain(detail)}\n")
                stream.flush()
                return
        except Exception:
            pass
        try:
            error_stream = sys.stderr
            if error_stream is not None and not getattr(error_stream, "closed", False):
                error_stream.write(_plain("[观测降级] " + detail) + "\n")
                error_stream.flush()
        except Exception:
            pass

    def _log_line(self, kind, text):
        try:
            plain = _plain(text)
            prefix = f"[{kind}] "
            if plain.startswith(prefix):
                plain = plain[len(prefix):]
            elif plain.startswith(f"[{kind}]"):
                plain = plain[len(kind) + 2:].lstrip()
            line = f"[{_utc_stamp()}] [{kind}] {plain}\n"
            self._log_stream.write(line)
            self._log_stream.flush()
        except Exception as exc:
            self._diagnose_output_failure("progress.log", exc)

    def _terminal_plain_line(self, text):
        try:
            if self._dynamic_active and self.is_tty:
                self.stream.write("\r\x1b[2K")
                self._dynamic_active = False
            self.stream.write(_plain(text) + "\n")
            self.stream.flush()
        except Exception as exc:
            self._dynamic_active = False
            self._diagnose_output_failure("terminal", exc)

    def _terminal_dynamic_line(self, text):
        try:
            self.stream.write("\r\x1b[2K" + _plain(text))
            self.stream.flush()
            self._dynamic_active = True
        except Exception as exc:
            self._dynamic_active = False
            self._diagnose_output_failure("terminal", exc)

    def emit(self, text, *, kind="事件", log=True, terminal=True):
        with self._lock:
            if self._closed and not log:
                return
            safe = _plain(text)
            if log:
                self._log_line(kind, safe)
            if terminal:
                self._terminal_plain_line(safe)

    def _status_text(self, *, include_overall_eta=True):
        outer = (f"外层轮次 {self.outer_round}/{self.outer_rounds}"
                 if self.outer_rounds else "外层轮次 -/-")
        inner = (f"内层尝试 {self.inner_attempt}/{self.inner_attempts}"
                 if self.inner_attempts else "内层尝试 -/-")
        stage = self.current_stage or "未开始"
        text = f"[总进度] {outer} | {inner} | 当前阶段={stage}"
        active = self._latest_active_role()
        if active:
            text += (f" | 角色={active.get('role')}:{active.get('task')}"
                     f" 工具调用={active.get('tool_calls', 0)}")
        if include_overall_eta:
            text += f" | 整体 ETA={self._overall_eta_text()}"
        return text

    def _overall_eta_text(self):
        if not self.outer_rounds or not self._round_durations:
            return "估算中"
        remaining = max(0, self.outer_rounds - self._completed_round_number)
        if remaining == 0:
            return "0.0s"
        average = sum(self._round_durations) / len(self._round_durations)
        return format_duration(average * remaining)

    def _active_task(self):
        if self._task_stack:
            return self._tasks.get(self._task_stack[-1])
        return None

    def _latest_active_role(self):
        if not self._active_roles:
            return None
        # Stable insertion order: the most recently started role is last.
        return list(self._active_roles.values())[-1]

    def _task_updated(self, task, *, final=False):
        with self._lock:
            now = self._clock()
            text = self._status_text(include_overall_eta=False) + " | " + task.render()
            # Throttle terminal output; dynamic TTY bars redraw repeatedly,
            # non-TTY lines remain prompt and flush every interval and at finish.
            last_terminal = self._last_terminal_by_task.get(id(task), 0.0)
            if final or now - last_terminal >= self.terminal_interval:
                if self.is_tty and not final:
                    self._terminal_dynamic_line(text)
                else:
                    if final and self.is_tty:
                        self._terminal_plain_line(text)
                    elif not final:
                        self._terminal_plain_line("[进度] " + text)
                self._last_terminal_by_task[id(task)] = now
            if final or now - self._last_summary_log >= self.summary_interval:
                self._log_line("进度摘要", text)
                self._last_summary_log = now

    def _task_finished(self, task, *, status):
        with self._lock:
            text = (f"[进度完成] {self._status_text(include_overall_eta=False)} | "
                    f"{task.render()} | 状态={status}")
            # Task completion is always shown and recorded, regardless of throttle.
            if self.is_tty:
                self._terminal_plain_line(text)
            else:
                self._terminal_plain_line(text)
            self._log_line("阶段进度", text)
            self._task_stack = [key for key in self._task_stack if key != id(task)]
            self._tasks.pop(id(task), None)
            self._last_terminal_by_task.pop(id(task), None)
            self._last_summary_log = self._clock()

    # -- public observer API -----------------------------------------------------
    def startup(self, *, model, profile, gpu, data_count, total_quota,
                round_quotas, dev, nice_rollouts, output):
        quota_text = "[" + ",".join(str(int(v)) for v in (round_quotas or ())) + "]"
        line1 = (f"[启动] 模型={model} | profile={profile} | GPU={gpu} "
                 f"| 数据量={data_count} 条")
        line2 = (f"[启动] 总配额={total_quota} | 三轮配额={quota_text} "
                 f"| dev={dev} | NICE rollouts={nice_rollouts} "
                 f"| 结果目录={Path(output)}")
        self.emit(line1, kind="启动")
        self.emit(line2, kind="启动")
        self._last_progress_change = self._clock()

    @contextmanager
    def stage(self, name, *, detail=None):
        name = str(name)
        with self._lock:
            self._stage_stack.append(self.current_stage)
            self.current_stage = name
            if detail:
                self.current_stage = f"{name} ({_plain(detail)})"
            self._last_progress_change = self._clock()
            line = self._status_text()
            self._log_line("阶段", f"开始 {line}")
            self._terminal_plain_line(line)
        started = self._clock()
        failed = None
        try:
            yield self
        except BaseException as exc:
            failed = type(exc).__name__ + ": " + str(exc)
            raise
        finally:
            with self._lock:
                elapsed = self._clock() - started
                status = "失败" if failed else "完成"
                message = (f"阶段={name} 状态={status} 耗时={format_duration(elapsed)}")
                if failed:
                    message += f" 错误={failed[:300]}"
                self._log_line("阶段", message)
                if failed:
                    self._terminal_plain_line(f"[阶段失败] {message}")
                if self._stage_stack:
                    self.current_stage = self._stage_stack.pop()
                else:
                    self.current_stage = None
                self._last_progress_change = self._clock()

    def progress(self, name, total=None, *, unit="项", skipped=0, detail=None):
        with self._lock:
            task = ProgressTask(self, name, total, unit=unit, skipped=skipped,
                                detail=detail)
            self._tasks[id(task)] = task
            self._task_stack.append(id(task))
            start_text = (f"[开始] {self._status_text(include_overall_eta=False)} "
                          f"| {task.name} 0/{'?' if task.total is None else task.total}"
                          + (f" 跳过={task.skipped}" if task.skipped else ""))
            self._log_line("进度开始", start_text)
            if not self.is_tty:
                self._terminal_plain_line(start_text)
            else:
                self._task_updated(task, final=False)
            self._last_progress_change = self._clock()
            return task

    def set_outer(self, round_index, rounds):
        with self._lock:
            self.outer_round = int(round_index)
            self.outer_rounds = int(rounds)
            if self.inner_attempts == 0:
                self.inner_attempt = 0
            self._last_progress_change = self._clock()
            line = self._status_text()
            self._log_line("总进度", line)
            self._terminal_plain_line(line)

    def set_inner(self, attempt, attempts, *, skipped=0):
        with self._lock:
            self.inner_attempt = int(attempt)
            self.inner_attempts = int(attempts)
            if (self.current_stage is None
                    or self.current_stage.startswith("内层尝试 ")):
                self.current_stage = f"内层尝试 {self.inner_attempt}/{self.inner_attempts}"
            self._last_progress_change = self._clock()
            line = self._status_text()
            if skipped:
                line += f" | 已跳过={skipped}"
            self._log_line("总进度", line)
            self._terminal_plain_line(line)

    def resume_summary(self, *, completed_rounds, total_rounds, skipped_attempts,
                       remaining_rounds, remaining_attempts, completed_attempts=0):
        line = (f"[恢复进度] 已完成轮次={completed_rounds}/{total_rounds}，"
                f"已完成尝试={completed_attempts}，跳过={skipped_attempts}，"
                f"剩余轮次={remaining_rounds}，剩余内层尝试上限={remaining_attempts} "
                f"| 已完成={completed_rounds} 跳过={skipped_attempts} "
                f"剩余={remaining_rounds + remaining_attempts}")
        self.emit(line, kind="恢复")

    def resume_round(self, *, round_index, total_rounds, total_attempts,
                     completed_attempts, skipped_attempts, remaining_attempts):
        line = (f"[恢复进度] 轮次={round_index}/{total_rounds} 内层尝试="
                f"已完成 {completed_attempts}/{total_attempts}，跳过={skipped_attempts}，"
                f"剩余={remaining_attempts}")
        self.emit(line, kind="恢复")

    def role_started(self, role, task):
        with self._lock:
            key = f"{role}:{task}"
            info = {"role": str(role), "task": str(task), "tool_calls": 0}
            self._active_roles[key] = info
            self._last_progress_change = self._clock()
            line = (f"[角色] 当前 角色={role} 任务={task} | 工具=待调用 "
                    f"| 调用=0 | tokens=输入0/输出0 | 状态=运行中")
            self._log_line("角色", line)
            self._terminal_plain_line(line)
            return key

    def role_finished(self, role, task, *, status, elapsed, input_tokens=0,
                      output_tokens=0, tools=(), tool_calls=0, model_calls=0,
                      error=None, key=None):
        with self._lock:
            active_key = key or f"{role}:{task}"
            self._active_roles.pop(active_key, None)
            self._last_progress_change = self._clock()
            tool_text = ",".join(str(v) for v in tools) if tools else "无"
            line = (f"[角色] 状态={status} 角色={role} 任务={task} | 工具={tool_text} "
                    f"| 调用=工具{tool_calls}/模型{model_calls} "
                    f"| tokens=输入{int(input_tokens or 0)}/输出{int(output_tokens or 0)} "
                    f"| 耗时={format_duration(elapsed)}")
            if error:
                line += f" | 错误={_plain(error)[:300]}"
            self._log_line("角色", line)
            self._terminal_plain_line(line)

    def inner_completed(self, *, round_index, total_rounds, attempt, max_attempts,
                        effective_samples, distribution, score, best_score,
                        updated_best):
        summary = "不可用"
        if isinstance(distribution, dict):
            if distribution.get("comparable") is False:
                summary = f"不可比({distribution.get('reason', '未知原因')})"
            else:
                parts = []
                for label, key in (("n", "n"), ("均值", "mean"), ("中位数", "median"),
                                   ("q25", "q25"), ("q75", "q75"),
                                   ("下尾", "lower_tail_mean"), ("标准差", "std")):
                    if distribution.get(key) is not None:
                        value = distribution.get(key)
                        if key == "n":
                            parts.append(f"n={value}")
                        else:
                            parts.append(f"{label}={_format_number(value)}")
                summary = " ".join(parts) if parts else "不可用"
        score_text = _format_number(score)
        best_text = _format_number(best_score)
        line = (f"[内层完成] 轮次={round_index}/{total_rounds} "
                f"尝试={attempt}/{max_attempts} | 有效样本={effective_samples} "
                f"| NICE分布: {summary} | 本次得分={score_text} "
                f"| 当前 best={best_text} | 更新 best={'是' if updated_best else '否'}")
        self.emit(line, kind="内层完成")

    def round_started(self, round_index, rounds, *, max_inner_attempts=0):
        with self._lock:
            self.outer_round = int(round_index)
            self.outer_rounds = int(rounds)
            self.inner_attempt = 0
            self.inner_attempts = int(max_inner_attempts or 0)
            self._round_started = self._clock()
            self._last_progress_change = self._round_started
            line = self._status_text()
            self._log_line("总进度", line)
            self._terminal_plain_line(line)

    def round_completed(self, *, round_index, total_rounds, trained_count,
                        dev_before, dev_after, decision, cost):
        now = self._clock()
        with self._lock:
            duration = (now - self._round_started
                        if self._round_started is not None else None)
            if duration is not None and duration >= 0:
                self._round_durations.append(duration)
            self._completed_round_number = max(self._completed_round_number,
                                               int(round_index))
            self._round_started = now
            self._last_progress_change = now
            before = _format_number(dev_before)
            after = _format_number(dev_after)
            if dev_before is not None and dev_after is not None:
                try:
                    delta = float(dev_after) - float(dev_before)
                    change = f"{before} -> {after} ({delta:+.4f})"
                except (TypeError, ValueError):
                    change = f"{before} -> {after}"
            else:
                change = f"{before} -> {after}"
            if isinstance(cost, dict):
                cost_text = (f"GPU时={_format_number(cost.get('gpu_hours'), 4)} "
                             f"USD={_format_number(cost.get('cost_usd'), 4)} "
                             f"回执={cost.get('cost_receipt') or '无'}")
            else:
                cost_text = str(cost)
            line = (f"[轮次完成] 轮次={round_index}/{total_rounds} "
                    f"| 实际训练条数={trained_count} | dev={change} "
                    f"| 判定={decision} | 成本={cost_text} "
                    f"| 本轮耗时={format_duration(duration)} "
                    f"| 整体 ETA={self._overall_eta_text()}")
            self._log_line("轮次完成", line)
            self._terminal_plain_line(line)

    def heartbeat(self, message=None):
        with self._lock:
            now = self._clock()
            waited = max(0.0, now - self._last_progress_change)
            task = self._active_task()
            line = f"[心跳] {self._status_text()} | 无新进度已等待={format_duration(waited)}"
            if task is not None:
                line += " | " + task.render()
            if message:
                line += " | " + _plain(message)
            self._log_line("进度摘要", line)
            self._terminal_plain_line(line)
            self._last_heartbeat = now

    def finish(self, *, ok=True, message=None):
        with self._lock:
            elapsed = self._clock() - self.started
            line = (f"[执行结束] 状态={'完成' if ok else '失败'} "
                    f"| 总耗时={format_duration(elapsed)} "
                    f"| 进度日志={self.log_path}")
            if message:
                line += f" | {_plain(message)}"
            self._log_line("结束", line)
            self._terminal_plain_line(line)
            self._last_progress_change = self._clock()

    def _heartbeat_loop(self):
        interval = min(self.heartbeat_seconds, self.summary_interval)
        interval = max(0.01, interval / 2.0)
        while not self._stop.wait(interval):
            now = self._clock()
            with self._lock:
                if self._closed:
                    return
                active = self._active_task() is not None or self.current_stage
                if not active:
                    continue
                if self.summary_interval >= 0 and now - self._last_summary_log >= self.summary_interval:
                    task = self._active_task()
                    text = self._status_text()
                    if task is not None:
                        text += " | " + task.render()
                    else:
                        text += " | 等待当前阶段"
                    self._log_line("进度摘要", text)
                    self._last_summary_log = now
                if (now - self._last_progress_change >= self.heartbeat_seconds
                        and now - self._last_heartbeat >= self.heartbeat_seconds):
                    # emit through the locked heartbeat helper
                    self.heartbeat()

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._stop.set()
        if self._heartbeat_thread is not None:
            self._heartbeat_thread.join(timeout=2.0)
        with self._lock:
            if self._dynamic_active and self.is_tty:
                self.stream.write("\n")
                self.stream.flush()
                self._dynamic_active = False
            try:
                self._log_stream.close()
            except Exception:
                pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def current_observer():
    return _CURRENT.get()


@contextmanager
def observing(observer):
    token = _CURRENT.set(observer)
    try:
        yield observer
    finally:
        _CURRENT.reset(token)


def _diagnose_observer(observer, component, exc):
    try:
        method = getattr(observer, "_diagnose_output_failure", None)
        if callable(method):
            method(component, exc)
    except Exception:
        pass


def diagnose_output_failure(observer, component, exc):
    """Best-effort one-line observer diagnostic; never affects main work."""
    _diagnose_observer(observer, component, exc)


def progress(name, total=None, *, unit="项", skipped=0, detail=None):
    observer = current_observer()
    if observer is None:
        return NullTask()
    try:
        return observer.progress(name, total, unit=unit, skipped=skipped, detail=detail)
    except Exception as exc:
        _diagnose_observer(observer, "progress", exc)
        return NullTask()


def active_progress(name=None):
    observer = current_observer()
    if observer is None:
        return None
    try:
        with observer._lock:
            if name is not None:
                for key in reversed(observer._task_stack):
                    task = observer._tasks.get(key)
                    if task is not None and task.name == name:
                        return task
            return observer._active_task()
    except Exception:
        return None


def advance_progress(n=1, *, name=None, status="completed", detail=None):
    try:
        task = active_progress(name)
        if task is not None:
            task.advance(n, status=status, detail=detail)
    except Exception as exc:
        _diagnose_observer(current_observer(), "advance-progress", exc)


@contextmanager
def stage(name, *, detail=None):
    observer = current_observer()
    if observer is None:
        yield None
        return
    context = None
    try:
        context = observer.stage(name, detail=detail)
        context.__enter__()
    except Exception as exc:
        _diagnose_observer(observer, "stage", exc)
        context = None
    try:
        yield observer if context is not None else None
    except BaseException:
        if context is not None:
            try:
                context.__exit__(*sys.exc_info())
            except Exception as exc:
                _diagnose_observer(observer, "stage-exit", exc)
        raise
    else:
        if context is not None:
            try:
                context.__exit__(None, None, None)
            except Exception as exc:
                _diagnose_observer(observer, "stage-exit", exc)
