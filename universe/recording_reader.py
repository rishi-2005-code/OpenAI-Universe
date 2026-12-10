"""Stream legacy Universe recordings without importing the live environment stack."""
import argparse
import json
import math
import os
import stat
from pathlib import Path

import numpy as np


class RecordingFormatError(ValueError):
    """A recording or binary reference is invalid or incomplete."""


def _array(ref, directory, max_array_bytes):
    name = ref['npyfile']
    if not isinstance(name, str) or Path(name).name != name:
        raise RecordingFormatError('Invalid sidecar filename')
    path = directory / name
    if path.is_symlink() or path.resolve().parent != directory or not path.is_file():
        raise RecordingFormatError('Missing or external sidecar: {}'.format(name))
    if not isinstance(ref['dtype'],str) or not ref['dtype']:
        raise RecordingFormatError('Invalid array dtype')
    dtype = np.dtype(ref['dtype'])
    if dtype.hasobject or dtype.fields is not None or dtype.subdtype is not None or dtype.itemsize == 0:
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
    # On platforms supporting O_NOFOLLOW, also reject a final-component
    # symlink swapped in between validation and open.
    fd = os.open(path, os.O_RDONLY | getattr(os,'O_NOFOLLOW',0) | getattr(os,'O_BINARY',0) | getattr(os,'O_NONBLOCK',0))
    with os.fdopen(fd,'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise RecordingFormatError('Sidecar is not a regular file')
        if offset + size > info.st_size:
            raise RecordingFormatError('Truncated array payload')
        stream.seek(offset)
        data = stream.read(size)
    if len(data) != size:
        raise RecordingFormatError('Truncated array payload')
    return np.frombuffer(data, dtype=dtype).reshape(shape).copy()


def iter_records(log_path, max_array_bytes=64 * 1024 * 1024, max_line_bytes=8 * 1024 * 1024):
    """Yield JSON records with reconstructed NumPy arrays, one record at a time.

    The byte limit applies per record, across all array references. No pickle
    or remote environment is needed. The JSONL line limit includes the newline.
    Invalid data raises a line-numbered error.
    """
    if type(max_array_bytes) is not int or max_array_bytes <= 0:
        raise ValueError('max_array_bytes must be a positive integer')
    if type(max_line_bytes) is not int or max_line_bytes <= 0:
        raise ValueError('max_line_bytes must be a positive integer')
    path = Path(log_path).resolve()
    with path.open('rb') as stream:
        line_number = 0
        while True:
            line = stream.readline(max_line_bytes + 1)
            if not line:
                break
            line_number += 1
            if len(line) > max_line_bytes:
                raise RecordingFormatError('{}:{}: JSON record exceeds line limit'.format(path, line_number))
            remaining = [max_array_bytes]

            def decode(obj):
                if obj.get('__type') != 'ndarray':
                    return obj
                result = _array(obj, path.parent, remaining[0])
                remaining[0] -= result.nbytes
                return result

            def unique_pairs(pairs):
                obj = {}
                for key, value in pairs:
                    if key in obj:
                        raise RecordingFormatError('Duplicate JSON key: {}'.format(key))
                    obj[key] = value
                return decode(obj)

            def invalid_constant(value):
                raise RecordingFormatError('Nonfinite JSON constant: {}'.format(value))

            def finite_float(value):
                result = float(value)
                if not math.isfinite(result):
                    raise RecordingFormatError('Nonfinite JSON number')
                return result

            try:
                record = json.loads(line.decode('utf-8'), object_pairs_hook=unique_pairs,
                                    parse_constant=invalid_constant, parse_float=finite_float)
                if not isinstance(record, dict) or not isinstance(record.get('type'), str):
                    raise RecordingFormatError('Expected a typed record')
            except (ValueError, TypeError, KeyError, OSError, OverflowError, RecursionError) as exc:
                raise RecordingFormatError('{}:{}: {}'.format(path, line_number, exc))
            yield record


def iter_steps(log_path, **kwargs):
    """Yield recorded step observations/actions, preserving original order.

    Missing observations remain None. Async steps are not assumed to be
    causally aligned transitions, and episode boundaries are not fabricated.
    """
    for record in iter_records(log_path, **kwargs):
        if record['type'] == 'step':
            yield record


def summarize(log_path, **kwargs):
    """Count explicit terminal flags; distinguish missing/invalid flags."""
    steps = missing = terminals = unknown = 0
    for step in iter_steps(log_path, **kwargs):
        steps += 1
        missing += step.get('observation') is None
        done = step.get('done')
        if type(done) is bool:
            terminals += int(done)
        else:
            unknown += 1
    return {'steps': steps, 'missing_observations': missing,
            'terminal_steps': terminals, 'unknown_terminal_flags': unknown}


def positive_int(value):
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Expected a positive integer') from exc
    if result <= 0:
        raise argparse.ArgumentTypeError('Expected a positive integer')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log_path', help='Universe JSONL file with adjacent binary sidecar')
    parser.add_argument('--max-line-bytes', type=positive_int, default=8 * 1024 * 1024)
    parser.add_argument('--max-array-bytes', type=positive_int, default=64 * 1024 * 1024)
    args = parser.parse_args(argv)
    try:
        result = summarize(args.log_path, max_line_bytes=args.max_line_bytes, max_array_bytes=args.max_array_bytes)
    except (RecordingFormatError, OSError) as exc:
        parser.exit(1, 'Recording error: {}\n'.format(exc))
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
