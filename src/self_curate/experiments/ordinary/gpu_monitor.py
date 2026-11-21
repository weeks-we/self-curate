"""Per-attempt NVML telemetry. GPU samples are real-only, CPU mocks never synthesize them."""
from contextlib import contextmanager
from pathlib import Path
from threading import Event,Thread
from datetime import datetime,timezone
import csv,time
from .common import run_id,write,event,sha,read


@contextmanager
def monitor(backend,config,output):
    root=Path(output);session=run_id();started=time.monotonic()
    real=backend.kind=='real';settings=config['runtime'].get('gpu_monitor',{})
    meta={'session_id':session,'synthetic':not real,'wall_scope':'this orchestrator attempt; includes model loading, generation, CPU wait and checkpoint IO; excludes workstation preparation'}
    event(root,'run_session_start',**meta)
    if not real:
        try:yield
        finally:
            write(root/('run-session-'+session+'.json'),{**meta,'wall_seconds':time.monotonic()-started,'gpu_measurements':None})
        return
    import pynvml as nv
    ids=config['hardware']['gpu_uuids']
    if len(ids)!=8 or len(set(ids))!=8:raise ValueError('GPU telemetry requires eight distinct authorized UUIDs')
    nv.nvmlInit()
    try:handles=[nv.nvmlDeviceGetHandleByUUID(u.encode()) for u in ids]
    except BaseException:
        nv.nvmlShutdown();raise
    stop=Event();failures=[];stats={u:{'samples':0,'utilization_sum':0.,'low_utilization_samples':0,'peak_memory_used_bytes':0,'power_samples':0,'power_sum_watts':0.} for u in ids}
    path=root/('gpu-utilization-'+session+'.csv')
    fields=['time_utc','session_id','elapsed_seconds','phase','gpu_uuid','gpu_utilization_percent','memory_controller_utilization_percent','memory_used_bytes','memory_total_bytes','power_watts']
    stream=path.open('x',newline='',encoding='utf-8');writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
    def sample():
        phase=None
        if (root/'state.json').exists():phase=read(root/'state.json').get('phase')
        for uid,handle in zip(ids,handles):
            util=nv.nvmlDeviceGetUtilizationRates(handle);memory=nv.nvmlDeviceGetMemoryInfo(handle)
            try:power=nv.nvmlDeviceGetPowerUsage(handle)/1000
            except nv.NVMLError:power=None
            elapsed=time.monotonic()-started
            writer.writerow({'time_utc':datetime.now(timezone.utc).isoformat(),'session_id':session,
                'elapsed_seconds':elapsed,'phase':phase,'gpu_uuid':uid,'gpu_utilization_percent':util.gpu,
                'memory_controller_utilization_percent':util.memory,'memory_used_bytes':memory.used,
                'memory_total_bytes':memory.total,'power_watts':power})
            s=stats[uid];s['samples']+=1;s['utilization_sum']+=util.gpu;s['low_utilization_samples']+=int(util.gpu<10)
            s['peak_memory_used_bytes']=max(s['peak_memory_used_bytes'],memory.used)
            if power is not None:s['power_samples']+=1;s['power_sum_watts']+=power
        stream.flush()
    def worker():
        while not stop.wait(settings['interval_seconds']):
            try:sample()
            except Exception as exc:
                failures.append(type(exc).__name__+': '+str(exc));event(root,'gpu_monitor_error',session_id=session,error=failures[-1]);break
    thread=None;completed=False
    try:
        sample()  # Fail before Initial/SFT if NVML authorization or required fields are unavailable.
        thread=Thread(target=worker,name='experiment-gpu-telemetry',daemon=True);thread.start()
        yield
        completed=True
    finally:
        stop.set()
        if thread is not None:thread.join()
        stream.flush();stream.close();nv.nvmlShutdown()
        summary={}
        for uid,s in stats.items():
            summary[uid]={'samples':s['samples'],'mean_gpu_utilization_percent':s['utilization_sum']/s['samples'] if s['samples'] else None,
                'fraction_samples_below_10_percent_utilization':s['low_utilization_samples']/s['samples'] if s['samples'] else None,
                'peak_memory_used_bytes':s['peak_memory_used_bytes'] if s['samples'] else None,
                'mean_sampled_power_watts':s['power_sum_watts']/s['power_samples'] if s['power_samples'] else None}
        write(root/('run-session-'+session+'.json'),{**meta,'wall_seconds':time.monotonic()-started,
            'orchestrator_returned_successfully':completed,'sampling_complete':not failures,'sampling_errors':failures,
            'gpu_measurements':summary,'gpu_csv':str(path.resolve()),'gpu_csv_sha256':sha(path),
            'note':'Sampled utilization is not training FLOPS efficiency; memory-controller utilization is not VRAM occupancy. Interrupted work and monetary cost are not inferred.'})
