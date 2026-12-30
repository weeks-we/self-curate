"""Bound terminal lines while tee retains the complete original run log."""
from __future__ import annotations

import re
import sys


def compact(line: str, limit: int = 1400) -> str:
    if len(line) <= limit:
        return line
    identifiers = re.findall(r"\bif-[0-9a-f]{64}\b", line)
    note = f" [完整行已写入 run.log；样本ID出现次数={len(identifiers)}] "
    return line[:450].rstrip() + note + line[-700:].lstrip()


if __name__ == "__main__":
    for raw in sys.stdin:
        print(compact(raw.rstrip("\n")), flush=True)
