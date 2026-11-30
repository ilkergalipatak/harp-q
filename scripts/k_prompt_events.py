"""Collect timings without introducing synchronization inside the measured prompt."""
import torch


class PromptEvents:
    def __init__(self):
        self.rows=[]
        self.stream=None

    def mark(self):
        active=torch.cuda.current_stream()
        if self.stream is None:self.stream=active
        if active!=self.stream:raise RuntimeError("prompt path changed compute stream")
        event=torch.cuda.Event(enable_timing=True)
        event.record(active)
        return event

    def start(self,name,depth):
        if self.rows and len(self.rows[-1])!=7:raise ValueError("unfinished projection")
        self.rows.append([name,depth,None,self.mark()])

    def expanded(self):
        self.rows[-1].append(self.mark())

    def linear(self,name,x,w):
        row=self.rows[-1]
        if len(row)!=5 or row[0]!=name or x.numel()!=16*x.shape[-1]:
            raise ValueError("unmatched 16-token expansion")
        row[2]=16
        row.append(self.mark())
        out=torch.nn.functional.linear(x,w)
        row.append(self.mark())
        return out

    def finish(self):
        # The normal client synchronizes and emits TOKEN before reading its receipts.
        if not self.rows or not self.rows[-1][-1].query():raise RuntimeError("unfinished GPU work")
        origin=self.rows[0][3]
        return [[*row[:3],*(round(origin.elapsed_time(e)*1e6) for e in row[3:])] for row in self.rows]
