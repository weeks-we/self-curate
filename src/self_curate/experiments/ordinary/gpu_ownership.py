"""Refuse overlapping/orphan GPU executions; never kill unknown processes."""
import time


def assert_idle(uuids,*,wait_seconds=10):
    import pynvml as nv
    if not uuids or len(set(uuids))!=len(uuids) or not all(u.startswith('GPU-') for u in uuids):
        raise ValueError('Explicit distinct GPU UUIDs are required')
    nv.nvmlInit()
    try:
        handles={u:nv.nvmlDeviceGetHandleByUUID(u.encode()) for u in uuids};deadline=time.monotonic()+wait_seconds
        while True:
            busy={u:[p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)] for u,handle in handles.items()}
            busy={u:pids for u,pids in busy.items() if pids}
            if not busy:return
            if time.monotonic()>=deadline:
                raise RuntimeError('Authorized GPUs are occupied; stop the previous execution before resume. No processes were killed: '+str(busy))
            time.sleep(.25)
    finally:nv.nvmlShutdown()
