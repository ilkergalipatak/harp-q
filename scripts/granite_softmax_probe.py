"""Probe six-key CUDA softmax independently of any real scores, with BF16-rounded inputs."""
import torch


def run():
    torch.use_deterministic_algorithms(True)
    for seed in (85123,29361):
        raw=torch.randn(192*1024,6,generator=torch.Generator().manual_seed(seed))
        score=(raw*2).to("cuda",torch.bfloat16).float()
        want=score.softmax(-1).bfloat16()
        exp=(score-score.amax(-1,keepdim=True)).exp()
        serial=torch.zeros_like(exp[:,:1])
        for j in range(6):serial=serial+exp[:,j:j+1]
        sums=torch.nn.functional.pad(exp,(0,2))
        for stride in (4,2,1):
            sums=sums+sums[:,torch.arange(8,device="cuda")^stride]
        errors=[int(((exp/d).bfloat16()!=want).sum()) for d in (serial,sums[:,:6])]
        print(seed,errors,flush=True)
        if not errors[0] or errors[1]:raise ValueError("unresolved short-row reduction")


if __name__=="__main__":run()
