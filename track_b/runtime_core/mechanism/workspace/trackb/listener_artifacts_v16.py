"""Coalesced durable listener snapshots without filesystem waits on capture."""
import json,threading,time
from .artifacts import write_json

class SnapshotWriter:
    def __init__(self,path,writer=write_json):
        self.path=path;self.writer=writer;self.condition=threading.Condition()
        self.pending=None;self.sequence=0;self.persisted=0;self.closing=False;self.error=None;self.writes=[]
        self.thread=threading.Thread(target=self._run,name='listener-artifact-writer',daemon=True)
        self.thread.start()

    def submit(self,value):
        # The JSON snapshot is immutable and contains all prior request records.
        # No filesystem operation or writer-held lock occurs in this caller.
        snapshot=json.dumps(value,ensure_ascii=False,allow_nan=False)
        with self.condition:
            if self.error:raise RuntimeError('Listener evidence writer failed') from self.error
            if self.closing:raise RuntimeError('Listener evidence writer already closed')
            self.sequence+=1;self.pending=(self.sequence,snapshot);self.condition.notify()

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda:self.pending is not None or self.closing)
                if self.pending is None:return
                sequence,snapshot=self.pending;self.pending=None
            started=time.monotonic()
            try:self.writer(self.path,json.loads(snapshot))
            except BaseException as exc:
                with self.condition:self.error=exc;self.condition.notify_all()
                return
            self.writes.append(dict(sequence=sequence,elapsed_ms=(time.monotonic()-started)*1000))
            with self.condition:self.persisted=sequence;self.condition.notify_all()

    def close(self,timeout=30):
        with self.condition:self.closing=True;self.condition.notify_all()
        self.thread.join(timeout)
        if self.thread.is_alive():raise TimeoutError('Listener evidence flush did not finish')
        if self.error:raise RuntimeError('Listener evidence writer failed') from self.error
        if self.persisted!=self.sequence:raise RuntimeError('Latest listener evidence was not persisted')
        return dict(submitted_snapshots=self.sequence,persisted_sequence=self.persisted,writes=self.writes,
                    coalesced_snapshots=self.sequence-len(self.writes),capture_waits_for_disk=False)
