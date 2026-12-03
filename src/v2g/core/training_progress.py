"""训练与评测实时进度条、耗时/预估剩余时间（ETA）监控与逐 Epoch CSV 记录器。

基于纯 Python 标准库实现，在 Windows PowerShell 交互终端与后台日志重定向中
均稳定输出；同时提供 EpochHistoryLogger，把每个 epoch 的 loss/RMSE/MAPE/MVR
实时刷盘到 CSV，便于事后复现绘制训练曲线。
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence


def format_duration_mmss(seconds: float) -> str:
    """将秒数格式化为可读的 mm:ss 或 hh:mm:ss 字符串。"""
    sec = max(0, int(round(seconds)))
    hours, rem = divmod(sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class TrainingProgressMonitor:
    """训练与评测通用进度条监视器（支持进度条、已用/剩余 ETA 与实时指标）。"""

    def __init__(
        self,
        title: str,
        total_steps: int,
        enabled: bool = True,
        bar_width: int = 22,
        non_tty_interval_steps: Optional[int] = None,
    ) -> None:
        self.title = str(title)
        self.total_steps = max(1, int(total_steps))
        self.enabled = bool(enabled)
        self.bar_width = max(10, int(bar_width))
        self.start_time = time.perf_counter()
        self.is_tty = bool(getattr(sys.stdout, "isatty", lambda: False)())
        # 非交互日志模式下默认仅输出约 4 条里程碑快照（25%/50%/75%/100%），避免刷屏
        self.non_tty_step = (
            max(1, int(non_tty_interval_steps))
            if non_tty_interval_steps is not None
            else max(1, self.total_steps // 4)
        )
        self._last_line_len = 0

    def _format_metrics(self, metrics: Optional[Mapping[str, float]]) -> str:
        if not metrics:
            return ""
        parts = []
        for key, val in metrics.items():
            fval = float(val)
            if abs(fval) >= 1000.0:
                parts.append(f"{key}={fval:,.1f}")
            elif abs(fval) >= 1.0:
                parts.append(f"{key}={fval:.3f}")
            else:
                parts.append(f"{key}={fval:.5f}")
        return " | " + " | ".join(parts)

    def update(
        self,
        current_step: int,
        metrics: Optional[Mapping[str, float]] = None,
        force: bool = False,
    ) -> None:
        """刷新当前进度步并输出实时进度条、已用时间、预计剩余时间与指标。"""
        if not self.enabled:
            return

        step = max(0, min(int(current_step), self.total_steps))
        is_first = step == 1
        is_last = step >= self.total_steps
        if (
            not self.is_tty
            and not force
            and not is_first
            and not is_last
            and (step % self.non_tty_step != 0)
        ):
            return

        elapsed = time.perf_counter() - self.start_time
        frac = step / float(self.total_steps)
        eta = (elapsed / frac - elapsed) if frac > 1e-9 else 0.0
        filled = int(round(self.bar_width * frac))
        bar = "#" * filled + "-" * (self.bar_width - filled)
        metric_str = self._format_metrics(metrics)

        line = (
            f"  [{self.title}] [{bar}] {frac * 100.0:5.1f}% ({step}/{self.total_steps}) "
            f"| 已用 {format_duration_mmss(elapsed)} | 预计剩余 {format_duration_mmss(eta)}{metric_str}"
        )

        if self.is_tty:
            pad = max(0, self._last_line_len - len(line))
            sys.stdout.write("\r" + line + (" " * pad))
            self._last_line_len = len(line)
            if is_last:
                sys.stdout.write("\n")
            sys.stdout.flush()
        else:
            print(line, flush=True)

    def close(self) -> None:
        """确保交互终端在提前结束或异常退出时正确换行。"""
        if self.enabled and self.is_tty and self._last_line_len > 0:
            sys.stdout.write("\n")
            sys.stdout.flush()
            self._last_line_len = 0


class EpochHistoryLogger:
    """逐 Epoch 训练过程指标 CSV 实时记录器（支持上下文管理与即时 flush）。"""

    def __init__(self, csv_path: str | Path, fieldnames: Sequence[str]) -> None:
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = list(fieldnames)
        self._file = open(self.csv_path, mode="w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.fieldnames)
        self._writer.writeheader()
        self._file.flush()

    def log(self, row: Mapping[str, object]) -> None:
        """写入单行 epoch 指标并立即刷盘。"""
        filtered: Dict[str, object] = {k: row.get(k, "") for k in self.fieldnames}
        self._writer.writerow(filtered)
        self._file.flush()

    def close(self) -> None:
        """关闭 CSV 文件句柄。"""
        if not self._file.closed:
            self._file.close()

    def __enter__(self) -> "EpochHistoryLogger":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
