"""Keep validated logical tensor IDs distinct from the authenticated MC1 wire names."""
from .anchor_native import CompactReader
from .mistral_cell_pack import wire_name


class CellReader(CompactReader):
    frame_name=staticmethod(wire_name)
