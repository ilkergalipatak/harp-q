"""One CPU child reader concurrent with the mandatory down acquisition. No lookahead routes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic_ns as clock
import torch
from replay_channel_bands import direct


def thread_read_bytes():
    return int(dict(v.split(':') for v in Path('/proc/thread-self/io').read_text().splitlines())['read_bytes'])


def down_ahead(base):
    class DownAhead(base):
        def setup(self,*args):
            super().setup(*args)
            self.worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='joint-io')
            self.next_down=None

        @staticmethod
        def direct(*args):
            # The other thread can read a different file at the same time.
            return direct(*args,counter=thread_read_bytes)

        def acquire(self,n,x,prefix):
            if self.next_down is None:return super().acquire(n,x,prefix)
            name,buf,d=self.next_down
            if (name!=n or prefix[n]!=d or x.device!=buf.device or
                self.stream!=torch.cuda.current_stream(x.device)):
                raise ValueError('out-of-order prefetched parent')
            self.next_down=None
            return buf,d

        def timed_children(self,i,up,ids):
            t=clock();batch=self.gather(i,up,ids)
            return batch,t,clock()

        def request(self,i,up,ids,x,prefix):
            if self.next_down is not None:raise ValueError('unconsumed prefetched parent')
            fut=self.worker.submit(self.timed_children,i,up,ids)
            down=up.replace('up_proj','down_proj');whole=self.device;half=self.reader.half
            # Both G0 matrices are equally large. Low up already used the first
            # slice; high up still needs it. Down alone can write the second.
            self.device=whole[half:2*half]
            try:
                lo=clock();buf,d=super().acquire(down,x,prefix);hi=clock()
            finally:self.device=whole
            if buf.numel()!=half or d!=1:raise ValueError('wrong down G0 prefix size')
            self.next_down=down,buf,d
            batch,t,u=fut.result()
            self.overlap.append([hi-lo,u-t,max(0,min(u,hi)-max(t,lo))])
            self.finish_children(i,ids,batch)

        def close(self):
            try:self.worker.shutdown(wait=True)
            finally:super().close()
    return DownAhead
