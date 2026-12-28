"""Immutable catalog patches shared by all requests reading a model snapshot."""

from collections.abc import Mapping


class PatchedRows(Mapping):
    """Keep a single base and copy only buckets containing changed IDs.

    None is a tombstone for a deleted base row. Rows inserted and then
    deleted since the last full load need no tombstone. A new version never
    references the previous version, even after many publications.
    """

    # A small flat patch is faster to read. Split only after several
    # thousand distinct edits, so copies remain local under sustained churn.
    _FLAT_LIMIT = 8192
    _COUNT = 4096

    def __init__(self, base, changed, updates):
        if isinstance(base, PatchedRows):
            self.base = base.base
            buckets = base._buckets.copy()
        else:
            self.base = base
            buckets = [{}]
        if len(buckets) == 1 and len(buckets[0]) + len(changed) > self._FLAT_LIMIT:
            flat = buckets[0]
            buckets = [{} for _ in range(self._COUNT)]
            for key, value in flat.items():
                buckets[hash(key) & (self._COUNT - 1)][key] = value
        self._mask = len(buckets) - 1
        size = len(base)
        copied = set()
        for key in changed:
            number = hash(key) & self._mask
            if number not in copied:
                buckets[number] = buckets[number].copy()
                copied.add(number)
            bucket = buckets[number]
            present = key in base
            if key in updates:
                bucket[key] = updates[key]
                size += not present
            elif present:
                if key in self.base:
                    bucket[key] = None
                else:
                    bucket.pop(key)
                size -= 1
        self._size = size
        self._buckets = buckets

    def __len__(self):
        return self._size

    def get(self, key, default=None):
        bucket = self._buckets[hash(key) & self._mask]
        if key not in bucket:
            return self.base.get(key, default)
        value = bucket[key]
        return default if value is None else value

    def lookup(self, keys):
        """Resolve a batch without one Python method call per candidate."""
        buckets, mask, base = self._buckets, self._mask, self.base.get
        if not mask:
            flat = buckets[0]
            return [flat[key] if key in flat else base(key) for key in keys]
        return [bucket[key] if key in (bucket := buckets[hash(key) & mask]) else base(key)
                for key in keys]

    def __getitem__(self, key):
        row = self.get(key)
        if row is None:
            raise KeyError(key)
        return row

    def __iter__(self):
        for key in self.base:
            if key in self:
                yield key
        for bucket in self._buckets:
            for key in bucket:
                if key not in self.base:
                    yield key


def lookup(rows, keys):
    if isinstance(rows, PatchedRows):
        return rows.lookup(keys)
    return list(map(rows.get, keys))
