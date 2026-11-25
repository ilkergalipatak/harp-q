"""CPU packed weights for the independent dense oracle, never the measured runtime."""
from math import prod

from .chunk_codec import checked_int, reassemble_chunks
from .chunk_container import ChunkedContainerReader
from .quantization import dequantize_prefix
from .integrity import crc32c


class PackedOracleWeights:
    def __init__(self, path, shapes, *, checksum=crc32c):
        self._matrices = {}
        self.packed_bytes = 0
        with ChunkedContainerReader(path, checksum=checksum) as reader:
            actual = {name: layout.original_shape for name, layout in reader.layouts.items()}
            if not shapes or actual != shapes:
                raise ValueError('oracle projection set or geometry mismatch')
            self.max_dense_bytes = max(prod(shape) for shape in actual.values()) * 4
            for name, layout in reader.layouts.items():
                matrix = reassemble_chunks(layout, {
                    (s, c): reader.read_chunk(name, s, c)
                    for s in range(layout.stage_count) for c in range(layout.chunk_count)
                }, prefix=layout.stage_count)
                self._matrices[name] = matrix
                self.packed_bytes += sum(s.packed_codes.nbytes + s.scales.nbytes for s in matrix.stages)

    def decode(self, name, prefix):
        matrix = self._matrices[name]
        return dequantize_prefix(matrix, checked_int(prefix, 'reference prefix', 1, matrix.stage_count))
