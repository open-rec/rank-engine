"""CPU inference projections tied to one immutable model/feature snapshot."""

from copy import copy
from itertools import islice

import numpy as np
import torch

from algorithm.rank.fm import FMModel
from algorithm.rank.lr import LRModel
from core.inference.rows import PatchedRows, lookup


class ProjectedScorer:
    """Move static LR/FM work to publication and feature refresh.

    FM retains each block's linear term, squared correction and factor
    projection. Summing projections before squaring preserves interactions
    between users, candidates, sessions and request features.
    """

    def __init__(self, model, snapshot):
        space = snapshot["space"]
        self.weight = model.linear.weight.detach().numpy().reshape(-1).copy()
        self.bias = model.linear.bias.detach().numpy().copy()
        self.factors = (model.factors.detach().numpy().copy()
                        if type(model) is FMModel else None)
        self.squared_factors = (np.square(self.factors)
                                if self.factors is not None else None)
        self.width = 2 + model.factor_dim if self.factors is not None else 1
        self.zero = np.zeros(self.width, dtype=np.float32)
        offset = 0
        self.blocks = {}
        for name, width in (("users", space.user_width),
                            ("items", space.item_width),
                            ("sessions", space.session_width)):
            rows = snapshot.get(name, {})
            indices = {}
            values = np.empty((len(rows), self.width), dtype=np.float32)
            iterator = iter(rows.items())
            # Bound temporary dense matrices during full feature refresh.
            for start in range(0, len(rows), 1024):
                chunk = list(islice(iterator, 1024))
                matrix = np.asarray([row for _, row in chunk], dtype=np.float32)
                if matrix.shape != (len(chunk), width):
                    raise ValueError("feature block does not match model dimension")
                values[start:start + len(chunk)] = self._project(matrix, offset)
                indices.update((identity, start + index)
                               for index, (identity, _) in enumerate(chunk))
            self.blocks[name] = (indices, values)
            offset += width
        self.dynamic_offset = offset

    def updated(self, snapshot, touched):
        """Reuse immutable blocks and project only the rows that changed."""
        replacement = copy(self)
        replacement.blocks = self.blocks.copy()
        offset = 0
        space = snapshot["space"]
        for name, width in (("users", space.user_width), ("items", space.item_width),
                            ("sessions", space.session_width)):
            if name in touched:
                rows = snapshot[name]
                changed = [key for key in touched[name] if key in rows]
                indices, previous = self.blocks[name]
                # The immutable index stores offsets into the dense base.
                # For changed rows store the projection itself instead. Never
                # compact the full matrix or reuse a slot from an older request.
                updates = {}
                if changed:
                    matrix = np.asarray([rows[key] for key in changed], dtype=np.float32)
                    if matrix.shape != (len(changed), width):
                        raise ValueError("incremental projection width mismatch")
                    updates = {key: row.copy() for key, row in zip(changed, self._project(matrix, offset))}
                ids = PatchedRows(indices, touched[name], updates)
                replacement.blocks[name] = (ids, previous)
            offset += width
        return replacement

    def _project(self, matrix, offset):
        end = offset + matrix.shape[1]
        linear = matrix @ self.weight[offset:end]
        if self.factors is None:
            return linear[:, None]
        projected = matrix @ self.factors[offset:end]
        correction = (np.square(matrix) @ self.squared_factors[offset:end]).sum(axis=1)
        return np.column_stack((linear, correction, projected))

    def _shared(self, name, identity):
        indices, values = self.blocks[name]
        index = indices.get(identity)
        if index is None:
            return self.zero
        return values[index] if isinstance(index, int) else index

    def candidates(self, candidate_ids):
        return lookup(self.blocks["items"][0], candidate_ids)

    def score(self, user_id, candidate_ids, session_id, dynamic_parts, candidates=None):
        indices, values = self.blocks["items"]
        if candidates is None:
            candidates = self.candidates(candidate_ids)
        # Advanced indexing gives this request its own writable array.
        if isinstance(indices, PatchedRows):
            offsets = []
            changed = []
            for i, row in enumerate(candidates):
                if isinstance(row, int):
                    offsets.append(row)
                else:
                    offsets.append(0)
                    changed.append(i)
            projected = (values[offsets] if len(values) else
                         np.empty((len(offsets), self.width), dtype=np.float32))
            if changed:
                projected[changed] = [candidates[i] for i in changed]
        else:
            projected = values[candidates]
        projected += self._shared("users", user_id)
        projected += self._shared("sessions", session_id)
        if dynamic_parts:
            matrix = np.concatenate(dynamic_parts, axis=1).astype(np.float32, copy=False)
            projected += self._project(matrix, self.dynamic_offset)
        logits = projected[:, 0] + self.bias
        if self.factors is not None:
            logits += .5 * (np.square(projected[:, 2:]).sum(axis=1) - projected[:, 1])
        with torch.inference_mode():
            return torch.sigmoid(torch.from_numpy(logits)).tolist()
