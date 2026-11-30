"""Prompt-only adapter for a physical path that consumes one position at a time."""
from .anchor_wire import decode_request


class OwnStream:
    def __init__(self, request, emit):
        self.horizon,self.inputs,_=decode_request(request,"own")
        self.prompt_len=len(self.inputs)
        self.emit=emit
        self.pos=None

    def ready(self):
        if self.pos is not None:raise ValueError("duplicate READY")
        self.pos=0
        self.emit("READY")

    def accept(self,pos,fed,predicted):
        if (self.pos!=pos or not 0<=pos<len(self.inputs) or fed!=self.inputs[pos]
                or type(predicted)!=int or not 0<=predicted<32000):
            raise ValueError("invalid physical token history")
        self.pos+=1
        step=pos-self.prompt_len+1
        if step<0:return
        self.emit("TOKEN",step,fed,predicted)
        if predicted!=2 and step+1<self.horizon:self.inputs.append(predicted)
