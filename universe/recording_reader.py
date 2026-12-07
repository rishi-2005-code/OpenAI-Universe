"""Stream legacy Universe recordings without importing the live environment stack."""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np


class RecordingFormatError(ValueError):
    """A recording or binary reference is invalid or incomplete."""


def _array(ref, directory, max_array_bytes):
    name = ref['npyfile']
    if not isinstance(name, str) or Path(name).name != name:
        raise RecordingFormatError('Invalid sidecar filename')
    path = directory / name
    if path.resolve().parent != directory or not path.is_file():
        raise RecordingFormatError('Missing or external sidecar: {}'.format(name))
    dtype = np.dtype(ref['dtype'])
    if dtype.hasobject or dtype.fields is not None or dtype.itemsize == 0:
        raise RecordingFormatError('Unsupported array dtype')
    shape = ref['shape']
    offset, size = ref['npyoff'], ref['size']
    if (not isinstance(shape, list) or len(shape) > 32 or
            any(type(dim) is not int or dim < 0 or dim > np.iinfo(np.intp).max for dim in shape) or
            type(offset) is not int or type(size) is not int or offset < 0 or size < 0 or
            ref['order'] != 'C'):
        raise RecordingFormatError('Invalid array metadata')
    count = math.prod(shape)
    if count * dtype.itemsize != size or size > max_array_bytes:
        raise RecordingFormatError('Invalid or oversized array payload')
    with path.open('rb') as stream:
        if offset + size > os.fstat(stream.fileno()).st_size:
            raise RecordingFormatError('Truncated array payload')
        stream.seek(offset)
        data = stream.read(size)
    if len(data) != size:
        raise RecordingFormatError('Truncated array payload')
    return np.frombuffer(data, dtype=dtype).reshape(shape).copy()


def iter_records(log_path, max_array_bytes=64 * 1024 * 1024):
    """Yield JSON records with reconstructed NumPy arrays, one record at a time.

    The byte limit applies per record, across all array references. No pickle
    or remote environment is needed. Invalid data raises a line-numbered error.
    """
    if type(max_array_bytes) is not int or max_array_bytes <= 0:
        raise ValueError('max_array_bytes must be a positive integer')
    path = Path(log_path).resolve()
    with path.open('r', encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            remaining = max_array_bytes

            def decode(obj):
                nonlocal remaining
                if obj.get('__type') != 'ndarray':
                    return obj
                result = _array(obj, path.parent, remaining)
                remaining -= result.nbytes
                return result

            try:
                record = json.loads(line, object_hook=decode)
                if not isinstance(record, dict) or not isinstance(record.get('type'), str):
                    raise RecordingFormatError('Expected a typed record')
            except (ValueError, TypeError, KeyError, OSError, OverflowError) as exc:
                raise RecordingFormatError('{}:{}: {}'.format(path, line_number, exc)) from exc
            yield record


def iter_steps(log_path, **kwargs):
    """Yield recorded step observations/actions, preserving original order.

    Missing observations remain None. Async steps are not assumed to be
    causally aligned transitions, and episode boundaries are not fabricated.
    """
    for record in iter_records(log_path, **kwargs):
        if record['type'] == 'step':
            yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log_path', help='Universe JSONL file with adjacent binary sidecar')
    args = parser.parse_args()
    steps = missing = terminals = 0
    for step in iter_steps(args.log_path):
        steps += 1
        missing += step.get('observation') is None
        terminals += bool(step.get('done'))
    print(json.dumps({'steps': steps, 'missing_observations': missing,
                      'terminal_steps': terminals}, sort_keys=True))


if __name__ == '__main__':
    main()
