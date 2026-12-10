import sys

import pytest

if sys.version_info < (3, 8):
    pytest.skip('Standalone reader requires Python 3.8+', allow_module_level=True)

import importlib.util
import json
from pathlib import Path

import numpy as np

# Loading this pure I/O module does not require vintage Gym, VNC or Docker.
spec = importlib.util.spec_from_file_location(
    'recording_reader', Path(__file__).resolve().parents[1] / 'universe' / 'recording_reader.py')
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)


def fixture(tmp_path):
    array = np.arange(12, dtype='>i2').reshape(3, 4)
    (tmp_path / 'data.bin').write_bytes(b'padding!' + array.tobytes())
    ref = {'__type': 'ndarray', 'shape': [3, 4], 'order': 'C',
           'dtype': '>i2', 'npyfile': 'data.bin', 'npyoff': 8, 'size': 24}
    return array, ref


def log(tmp_path, records):
    path = tmp_path / 'run.jsonl'
    path.write_text(''.join(json.dumps(record) + '\n' for record in records))
    return path


def test_roundtrip_and_missing_observation(tmp_path):
    array, ref = fixture(tmp_path)
    path = log(tmp_path, [{'type': 'notes'}, {'type': 'reset'},
                         {'type': 'step', 'observation': {'vision': ref}, 'done': False},
                         {'type': 'step', 'observation': None, 'done': True}])
    first, second = reader.iter_steps(path)
    actual = first['observation']['vision']
    np.testing.assert_array_equal(actual, array)
    assert actual.dtype == array.dtype and actual.flags.writeable
    assert second['observation'] is None and second['done'] is True


@pytest.mark.parametrize('changes', [
    {'npyfile': '../data.bin'}, {'dtype': 'object'}, {'size': 23},
    {'npyoff': 100}, {'shape': [-1, 12]}, {'order': 'F'}, {'npyoff': True},
])
def test_rejects_invalid_references(tmp_path, changes):
    _, ref = fixture(tmp_path)
    ref.update(changes)
    path = log(tmp_path, [{'type': 'notes'}, {'type': 'step', 'observation': ref}])
    with pytest.raises(reader.RecordingFormatError, match='run.jsonl:2:'):
        list(reader.iter_records(path))


def test_limits_total_bytes_per_record(tmp_path):
    _, ref = fixture(tmp_path)
    path = log(tmp_path, [{'type': 'step', 'observation': [ref, ref]}])
    with pytest.raises(reader.RecordingFormatError, match='oversized'):
        list(reader.iter_records(path, max_array_bytes=47))
    assert len(list(reader.iter_records(path, max_array_bytes=48))) == 1


def test_invalid_json_is_line_numbered(tmp_path):
    path = tmp_path / 'run.jsonl'
    path.write_text('{"type":"reset"}\n{broken\n')
    with pytest.raises(reader.RecordingFormatError, match='run.jsonl:2:'):
        list(reader.iter_records(path))

def test_json_line_limit_and_invalid_utf8(tmp_path):
    path = tmp_path / 'run.jsonl'
    first = b'{"type":"reset"}\n'
    path.write_bytes(first + b'{"type":"step","notes":"' + b'x'*200 + b'"}\n')
    records = reader.iter_records(path, max_line_bytes=32)
    assert next(records)['type'] == 'reset'
    with pytest.raises(reader.RecordingFormatError, match='run.jsonl:2: JSON record exceeds line limit'):
        next(records)
    path.write_bytes(first)
    assert len(list(reader.iter_records(path,max_line_bytes=len(first)))) == 1
    path.write_bytes(first + b'\xff\n')
    with pytest.raises(reader.RecordingFormatError, match='run.jsonl:2:'):
        list(reader.iter_records(path))

@pytest.mark.parametrize('line', [
    '{"type":"step","type":"reset"}',
    '{"type":"step","info":{"x":1,"x":2}}',
    '{"type":"step","reward":NaN}',
    '{"type":"step","reward":Infinity}',
])
def test_rejects_ambiguous_json(tmp_path, line):
    path = tmp_path / 'run.jsonl'
    path.write_text('{"type":"reset"}\n' + line + '\n')
    with pytest.raises(reader.RecordingFormatError, match='run.jsonl:2:'):
        list(reader.iter_records(path))

def test_overflowing_json_number(tmp_path):
    path = tmp_path / 'run.jsonl'
    path.write_text('{"type":"step","reward":1e999}\n')
    with pytest.raises(reader.RecordingFormatError, match='run.jsonl:1: Nonfinite JSON number'):
        list(reader.iter_records(path))

def test_summary_distinguishes_unknown_terminal_flags(tmp_path):
    path = log(tmp_path, [
        {'type':'reset'},
        {'type':'step','observation':{},'done':True},
        {'type':'step','observation':None,'done':False},
        {'type':'step','done':'false'},
        {'type':'step','done':1},
        {'type':'step'},
    ])
    assert reader.summarize(path) == {
        'steps':5,'missing_observations':4,'terminal_steps':1,'unknown_terminal_flags':3}

def test_cli_limits_and_concise_errors(tmp_path, capsys):
    path = log(tmp_path,[{'type':'step','done':True}])
    reader.main([str(path),'--max-line-bytes','100'])
    assert json.loads(capsys.readouterr().out)['terminal_steps']==1
    with pytest.raises(SystemExit) as exc:
        reader.main([str(path),'--max-line-bytes','5'])
    assert exc.value.code==1
    assert 'JSON record exceeds line limit' in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        reader.main([str(path),'--max-array-bytes','0'])
    assert exc.value.code==2

def test_nonstring_dtype_rejected(tmp_path):
    _, ref = fixture(tmp_path)
    ref['dtype'] = None
    path = log(tmp_path,[{'type':'step','observation':ref}])
    with pytest.raises(reader.RecordingFormatError,match='Invalid array dtype'):
        list(reader.iter_records(path))

def test_symlinked_sidecar_rejected(tmp_path):
    _, ref = fixture(tmp_path)
    link=tmp_path/'alias.bin'
    try:
        link.symlink_to(tmp_path/'data.bin')
    except (OSError,NotImplementedError):
        pytest.skip('Symlinks unavailable')
    ref['npyfile']='alias.bin'
    path=log(tmp_path,[{'type':'step','observation':ref}])
    with pytest.raises(reader.RecordingFormatError,match='sidecar'):
        list(reader.iter_records(path))

def test_subarray_dtype_cannot_change_observation_shape(tmp_path):
    _, ref = fixture(tmp_path)
    ref.update(dtype="(2,)i2",shape=[6],size=24)
    path=log(tmp_path,[{"type":"step","observation":ref}])
    with pytest.raises(reader.RecordingFormatError,match="Unsupported array dtype"):
        list(reader.iter_records(path))

def test_scalar_dtype_preserves_explicit_zero_dimensional_shape(tmp_path):
    _, ref = fixture(tmp_path)
    ref.update(shape=[],size=2)
    path=log(tmp_path,[{"type":"step","observation":ref}])
    result=next(reader.iter_steps(path))["observation"]
    assert result.shape==()
    assert result.dtype==np.dtype(">i2")
