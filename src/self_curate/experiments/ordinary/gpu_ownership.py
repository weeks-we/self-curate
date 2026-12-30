"""Refuse overlapping/orphan GPU executions; never kill unknown processes."""
import time
import os
from pathlib import Path

GIB = 1024 ** 3
MIN_FREE = 13 * GIB


def adaptive(uuid):
    serial = os.environ.get("DUAL4090_SERIAL_UUID")
    return (bool(uuid and serial) and uuid == (os.environ.get("DUAL4090_RESUME_UUID") or serial)
            and os.environ.get("DUAL4090_AUTO_MEMORY") == "1")


def other_user(pid):
    # Never exempt our own account's orphan engines or unidentifiable processes.
    try:
        return (type(pid) is int and pid > 0 and hasattr(os, "getuid")
                and Path(f"/proc/{pid}").stat().st_uid != os.getuid())
    except OSError:
        return False


def blocking(uuid, rows):
    if not adaptive(uuid):
        return rows
    return [r for r in rows if not other_user(r.get("pid"))]


def serving_fraction(free, total, ceiling):
    if not MIN_FREE <= free <= total:
        raise RuntimeError(f"GPU free {free/GIB:.2f} GiB, need at least {MIN_FREE/GIB:g} GiB")
    # vLLM takes a fraction of total physical VRAM. Round down to 0.1%.
    return min(float(ceiling), ((free - 3 * GIB // 2) * 1000 // total) / 1000)


def limit_torch(torch):
    free, total = torch.cuda.mem_get_info(0)
    # mem_get_info already excludes the initialized CUDA context.
    if not GIB < free <= total:
        raise RuntimeError("Insufficient CUDA memory for shared single-card execution")
    fraction = (free - GIB) / total
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    print(f"[GPU] torch allocator limit={(free-GIB)/GIB:.2f} GiB", flush=True)



def assert_idle(uuids,*,wait_seconds=10, serving_util=None):
    import pynvml as nv
    if not uuids or len(set(uuids))!=len(uuids) or not all(u.startswith('GPU-') for u in uuids):
        raise ValueError('Explicit distinct GPU UUIDs are required')
    nv.nvmlInit()
    try:
        handles={u:nv.nvmlDeviceGetHandleByUUID(u.encode()) for u in uuids};deadline=time.monotonic()+wait_seconds
        while True:
            busy={u:[p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)] for u,handle in handles.items()}
            if len(uuids)==1 and adaptive(uuids[0]):
                gpu=uuids[0]
                busy[gpu]=[pid for pid in busy[gpu] if not other_user(pid)]
                memory=nv.nvmlDeviceGetMemoryInfo(handles[gpu])
                limit=serving_fraction(memory.free, memory.total, 1.0)
                if serving_util is not None and float(serving_util)>limit:
                    raise RuntimeError(f"Free VRAM dropped before vLLM launch: safe fraction {limit:.3f}")
            busy={u:pids for u,pids in busy.items() if pids}
            if not busy:return
            if time.monotonic()>=deadline:
                raise RuntimeError('Authorized GPUs are occupied; stop the previous execution before resume. No processes were killed: '+str(busy))
            time.sleep(.25)
    finally:nv.nvmlShutdown()
