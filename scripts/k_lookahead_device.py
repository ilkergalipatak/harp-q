"""An opt-in full-prefix schedule only for the seven compulsory projections of a dense block."""
from harpq.k_anchor import WIDTH
from harpq.k_lookahead import OneAhead
from k_fused_device import FusedResident


ROLES=("attn_q","attn_k","attn_v","attn_output","ffn_gate","ffn_up","ffn_down")


class AheadResident(FusedResident):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.ahead=OneAhead(self.reader.load)
        self.in_block=None

    def reset(self):
        super().reset()
        if hasattr(self,"ahead"):self.ahead.reset()

    def disk_parts(self,name,depth):
        if self.ahead.active:return self.ahead.take(name,depth)
        return super().disk_parts(name,depth)

    def linear(self,name,x,arm):
        if x.numel()!=x.shape[-1] or arm!="full":return super().linear(name,x,arm)
        key=self.mapping[name];base,idx,role,suffix=key.split(".")
        if base!="blk" or suffix!="weight":raise ValueError("unexpected dense projection")
        if role==ROLES[0]:
            block=[f"blk.{idx}.{r}.weight" for r in ROLES]
            self.ahead.begin([(n,len(WIDTH[self.index[n]["kind"]])) for n in block
                              if n not in self.host and n not in self.device])
            self.in_block=iter(block)
        if self.in_block is None or next(self.in_block,None)!=key:raise ValueError("different block order")
        result=self.scheduled_linear(name,x,arm)
        if role==ROLES[-1]:
            self.ahead.end();self.in_block=None
        return result

    def scheduled_linear(self,name,x,arm):
        return super().linear(name,x,arm)
