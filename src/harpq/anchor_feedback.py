"""One request's writable greedy feedback transcript; never edit the archived corpus."""
import numpy as np


class Feedback:
    def __init__(self,ids,row):
        if ids.shape!=(64,64) or ids.dtype!=np.dtype('<i8') or row not in range(4):
            raise ValueError('unexpected prompt geometry')
        self.ids=ids.copy();self.row=row;self.predictions=[]
        self.ids[row,16:]=-1  # fail closed instead of accidentally consuming a teacher token

    def step(self,j,pred):
        if type(pred)!=int or not 0<=pred<32000 or not 0<=j<=8 or len(self.predictions)!=j:
            raise ValueError('invalid feedback order or vocabulary ID')
        consumed=int(self.ids[self.row,15+j]) if j else None
        if j and consumed!=self.predictions[-1]:raise ValueError('consumed a different token')
        self.ids[self.row,16+j]=pred;self.predictions.append(pred)
        return consumed,pred


def comparable(reference,candidate):
    if not reference or len(reference)!=len(candidate):raise ValueError('unaligned predictions')
    first=next((j for j,(a,b) in enumerate(zip(reference,candidate,strict=True)) if a!=b),len(reference))
    return first,min(first+1,len(reference))
