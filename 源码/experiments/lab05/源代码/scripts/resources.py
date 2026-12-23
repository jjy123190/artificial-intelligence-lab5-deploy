"""Read-only sampled resource telemetry. GPU figures are device totals, not model-only allocations."""
import datetime, hashlib, json, math, os, shutil, subprocess, threading, time
from pathlib import Path
import psutil

class ResourceSampler:
    def __init__(self,interval=1.0,gpu=True):
        self.interval=interval; self.gpu=gpu; self.samples=[]; self.stop_event=threading.Event()
        self.gpu_command=shutil.which('nvidia-smi'); self.rtk=shutil.which('rtk')
    def sample(self):
        vm=psutil.virtual_memory(); p=psutil.Process()
        row={'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'system_ram_used':vm.used,'system_ram_available':vm.available,'python_rss':p.memory_info().rss}
        try:
            row['ollama_rss_sum']=sum(x.info['memory_info'].rss for x in psutil.process_iter(['name','memory_info']) if x.info['memory_info'] and 'ollama' in (x.info['name'] or '').lower())
        except (psutil.Error, OSError): row['ollama_rss_sum']=None
        if self.gpu and self.gpu_command and self.rtk:
            try:
                # RTK stderr can contain bytes invalid in the Windows GBK locale.
                # Decode both pipes explicitly so telemetry cannot raise reader-thread errors.
                c=subprocess.run([self.rtk,'proxy',self.gpu_command,'--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=5,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                if c.returncode!=0: raise ValueError(f'GPU probe returned exit {c.returncode}')
                lines=c.stdout.strip().splitlines()
                if not lines: raise ValueError('GPU probe returned no values')
                values=[float(x.strip()) for x in lines[-1].split(',')]
                if len(values)!=4 or not all(math.isfinite(x) for x in values): raise ValueError('GPU probe returned invalid values')
                row.update(dict(zip(['gpu_used_mib','gpu_total_mib','gpu_util_percent','gpu_temp_c'],values)))
            except (ValueError,OSError,subprocess.TimeoutExpired) as exc:
                row['gpu_probe_error']=f'{type(exc).__name__}: {exc}'
        self.samples.append(row)
    def _run(self):
        while not self.stop_event.wait(self.interval): self.sample()
    def __enter__(self):
        self.sample(); self.thread=threading.Thread(target=self._run,daemon=True); self.thread.start(); return self
    def __exit__(self,*args):
        self.stop_event.set(); self.thread.join(timeout=8); self.sample()
    def summary(self):
        cols=['python_rss','system_ram_used','ollama_rss_sum','gpu_used_mib','gpu_util_percent','gpu_temp_c']
        out={f'peak_sampled_{c}':max((r[c] for r in self.samples if r.get(c) is not None),default=None) for c in cols}
        out.update({'telemetry_schema_version':2,'collector_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'gpu_probe_error_count':sum('gpu_probe_error' in r for r in self.samples),'samples':len(self.samples),'sample_interval_s':self.interval,'min_system_ram_available':min((r['system_ram_available'] for r in self.samples),default=None),
         'notes':'Sampled peaks may miss spikes; configured interval excludes probe time. GPU is whole-device total; Ollama RSS sum can double-count shared pages; system RAM includes other applications.'})
        return out
