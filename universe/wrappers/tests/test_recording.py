"""Regression coverage for asynchronous recording and shutdown."""
import json
import threading

import numpy as np
import pytest

from universe.spaces import KeyEvent, PointerEvent
from universe.wrappers.recording import RecordingWriter


def records(directory, writer):
    with open(str(directory.join(writer.log_fn))) as stream:
        return [json.loads(line) for line in stream]


def test_async_snapshot_and_close(tmpdir):
    writer = RecordingWriter(str(tmpdir), 'snapshot', 0)
    started = threading.Event()
    release = threading.Event()
    original = writer.write_item

    def delayed(item):
        started.set()
        assert release.wait(5)
        original(item)

    writer.write_item = delayed
    image = np.arange(12, dtype=np.uint8).reshape(3, 4)[:, ::-1]
    expected = image.copy()
    info = {'events': ['initial']}
    try:
        writer(type='step', observation={'vision': image}, info=info,
               action=[KeyEvent(65, True), PointerEvent(3, 4, 1)],
               done=np.bool_(False))
        assert started.wait(5)
        image[:] = 0
        info['events'].append('late')
    finally:
        release.set()
        writer.close()
    writer.close()
    assert not writer.t.is_alive()
    record, = records(tmpdir, writer)
    assert record['info'] == {'events': ['initial']}
    assert record['action'] == [['KeyEvent', 65, True], ['PointerEvent', 3, 4, 1]]
    assert record['done'] is False
    ref = record['observation']['vision']
    with open(str(tmpdir.join(writer.bin_fn)), 'rb') as stream:
        stream.seek(ref['npyoff'])
        actual = np.frombuffer(stream.read(ref['size']), dtype=ref['dtype'])
    np.testing.assert_array_equal(actual.reshape(ref['shape']), expected)
    with pytest.raises(RuntimeError, match='closed'):
        writer(type='step')


def test_sync_write_is_immediately_visible(tmpdir):
    writer = RecordingWriter(str(tmpdir), 'sync', 0, async_write=False)
    try:
        assert writer.t is None
        writer(type='step', reward=np.float32(2.5))
        assert records(tmpdir, writer) == [{'type': 'step', 'reward': 2.5}]
    finally:
        writer.close()


def test_background_failure_is_reported(tmpdir):
    writer = RecordingWriter(str(tmpdir), 'failure', 0)

    def fail(item):
        raise OSError('disk full')

    writer.write_item = fail
    writer(type='step')
    writer.t.join(5)
    assert not writer.t.is_alive()
    with pytest.raises(RuntimeError, match='Recording write failed'):
        writer(type='step')
    with pytest.raises(RuntimeError, match='Recording write failed'):
        writer.close()


def test_object_arrays_are_rejected(tmpdir):
    writer = RecordingWriter(str(tmpdir), 'object', 0)
    try:
        with pytest.raises(TypeError, match='Object arrays'):
            writer(observation=np.array([object()], dtype=object))
    finally:
        writer.close()
