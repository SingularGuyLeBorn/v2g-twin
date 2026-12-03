"""训练与多日评测实时进度条、耗时/预估剩余时间（ETA）与损失变化监控工具。

设计特点：
  1. 零第三方强依赖（纯标准库实现，不依赖 tqdm，在 Windows PowerShell / Linux / 日志重定向下均稳定无乱码）；
  2. 自动识别交互终端与日志文件：
     - 交互终端（TTY）下采用单行原地刷新进度条（\\r），实时展示进度百分比、已用时间、预计剩余时间（ETA）、
       当前单日成本以及 Actor / Critic / Value / Fitness 损失变化；
     - 非交互日志流下按固定步长（或时间间隔）逐行实时 flush 输出，避免刷屏同时确保后台任务可随时追踪进度；
  3. 单元测试可通过 show_progress=False 静默关闭，保证测试输出干净。
"""

from __future__ import annotations

import sys
import time
from typing import Dict, Optional


def format_duration_mmss(seconds: float) -> str:
    """将秒数格式化为可读的 mm:ss 或 hh:mm:ss 字符串。"""
    sec = max(0, int(round(seconds)))
    hours, rem = divmod(sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class TrainingProgressMonitor:
    """训练与评测通用进度条监视器（支持进度条、已用/剩余 ETA、实时 loss 与成本指标）。"""

    def __init__(
        self,
        title: str,
        total_steps: int,
        enabled: bool = True,
        bar_width: int = 22,
        non_tty_interval_steps: Optional[int] = None,
    ):
        self.title = title
        self.total_steps = max(1, int(total_steps))
        self.enabled = bool(enabled)
        self.bar_width = max(10, int(bar_width))
        self.start_time = time.perf_counter()
        self.is_tty = bool(getattr(sys.stdout, "isatty", lambda: False)())
        # 非交互模式下默认大约输出 10~15 条均匀进度快照，兼顾实时可见与日志整洁
        self.non_tty_step = (
            max(1, int(non_tty_interval_steps))
            if non_tty_interval_steps is not None
            else max(1, self.total_steps // 12)
        )
        self._last_line_len = 0

    def _format_metrics(self, metrics: Optional[Dict[str, float]]) -> str:
        if not metrics:
            return ""
        parts = []
        for key, val in metrics.items():
            if abs(val) >= 1000.0:
                parts.append(f"{key}={val:,.1f}")
            elif abs(val) >= 1.0:
                parts.append(f"{key}={val:.3f}")
            else:
                parts.append(f"{key}={val:.5f}")
        return " | " + " | ".join(parts)

    def update(self, current_step: int, metrics: Optional[Dict[str, float]] = None, force: bool = False):
        """更新当前进度步并输出实时进度条、已用耗时、预估剩余时间与损失/成本指标。"""
        if not self.enabled:
            return

        step = max(0, min(int(current_step), self.total_steps))
        is_first = step == 1
        is_last = step >= self.total_steps
        if not self.is_tty and not force and not is_first and not is_last and (step % self.non_tty_step != 0):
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

    def close(self):
        """确保交互终端在提前结束时正确换行。"""
        if self.enabled and self.is_tty and self._last_line_len > 0:
            sys.stdout.write("\n")
            sys.stdout.flush()
            self._last_line_len = 0
