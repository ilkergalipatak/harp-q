"""Planning only: a late lane can reuse the current weight at a different position."""
from .mc1_delayed import LateLanes
from .two_ready import Lanes


class MixedPosition(LateLanes):
    def next(self,policy):
        if self.prompts[1] is None:
            return super().next(policy)
        return Lanes.next(self,policy)
