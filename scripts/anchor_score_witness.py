"""Untimed diagnostic add-on. Count admitted warm frame bytes and save every score row, not weights."""
import numpy as np
from harpq.integrity import sha256_file
from run_anchor_decode import proc_reads


class ScoreWitness:
    def __init__(self,reader,root):
        root.mkdir(mode=0o700)
        self.root=root;self.steps=[];self.calls=self.frames=self.size=0
        original=reader._check_frames
        def checked(raw,frame,links):
            valid=original(raw,frame,links)
            if valid:
                self.calls+=1;self.frames+=len(links);self.size+=len(raw)
            return valid
        reader._check_frames=checked

    def start(self):
        self.calls=self.frames=self.size=0
        self.read=proc_reads()

    def end(self,logits):
        process=proc_reads()-self.read
        path=self.root/f'{len(self.steps)}.npy'
        np.save(path,logits[0].contiguous().cpu().numpy(),allow_pickle=False)
        self.steps.append(dict(sha=sha256_file(path),frame_calls=self.calls,frames=self.frames,
                               frame_bytes=self.size,process_reads=process))
