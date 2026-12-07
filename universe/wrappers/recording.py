import logging
import time
import os
import json
import numpy as np
import threading
from six.moves import queue
from universe import rewarder, spaces, vectorized, pyprofile
from universe.utils import random_alphanumeric
from universe.spaces.joystick_event import JoystickEvent

logger = logging.getLogger(__name__)
extra_logger = logging.getLogger('universe.extra.'+__name__)


class Recording(vectorized.Wrapper):
    """
Record all action/observation/reward/info to a log file.

It will do nothing, unless given a (recording_dir='/path/to/results') argument.
recording_policy can be one of:
    'capped_cubic' will record a subset of episodes (those that are a perfect cube: 0, 1, 8, 27, 64, 125, 216, 343, 512, 729, 1000, and every multiple of 1000 thereafter).
    'always' records all
    'never' records none
recording_notes can be used to record hyperparameters in the log file

The format is line-separated json, with large observations stored separately in binary.

The universe-viewer project (http://github.com/openai/universe-viewer) provides a browser-based UI
for examining logs.

"""

    def __init__(self, env, recording_dir=None, recording_policy=None, recording_notes=None):
        super(Recording, self).__init__(env)
        self._log_n = None
        self._episode_ids = None
        self._step_ids = None
        self._episode_id_counter = 0
        self._env_semantics_autoreset = env.metadata.get('semantics.autoreset', False)
        self._env_semantics_async = env.metadata.get('semantics.async', False)
        self._async_write = self._env_semantics_async

        self._recording_dir = recording_dir
        if self._recording_dir is not None:
            if recording_policy == 'never' or recording_policy is False:
                self._recording_policy = lambda episode_id: False
            elif recording_policy == 'always' or recording_policy is True:
                self._recording_policy = lambda episode_id: True
            elif recording_policy == 'capped_cubic' or recording_policy is None:
                self._recording_policy = lambda episode_id: (int(round(episode_id ** (1. / 3))) ** 3 == episode_id) if episode_id < 1000 else episode_id % 1000 < 2
            else:
                self._recording_policy = recording_policy
        else:
            self._recording_policy = lambda episode_id: False
        logger.info('Running Recording wrapper with recording_dir=%s policy=%s. To change this, pass recording_dir="..." to env.configure.', self._recording_dir, recording_policy)

        self._recording_notes = {
            'env_id': env.spec.id,
            'env_metadata': env.metadata,
            'env_spec_tags': env.spec.tags,
            'env_semantics_async': self._env_semantics_async,
            'env_semantics_autoreset': self._env_semantics_autoreset,
        }
        if recording_notes is not None:
            self._recording_notes.update(recording_notes)

        if self._recording_dir is not None:
            os.makedirs(self._recording_dir, exist_ok=True)

        self._instance_id = random_alphanumeric(6)

    def _get_episode_id(self):
        ret = self._episode_id_counter
        self._episode_id_counter += 1
        return ret

    def _get_writer(self, i):
        """
        Returns a tuple of (log_fn, log_f, bin_fn, bin_f) to be written to by vectorized env channel i
        Or all Nones if recording is inactive on that channel
        """
        if self._recording_dir is None:
            return None
        if self._log_n is None:
            self._log_n = [None] * self.n
        if self._log_n[i] is None:
            self._log_n[i] = RecordingWriter(self._recording_dir, self._instance_id, i, async_write=self._async_write)
            self._log_n[i](type='notes', notes=self._recording_notes)
        return self._log_n[i]

    def _reset(self):
        if self._episode_ids is None:
            self._episode_ids = [None] * self.n
        if self._step_ids is None:
            self._step_ids = [None] * self.n

        for i in range(self.n):
            writer = self._get_writer(i)
            if writer is not None:
                writer(type='reset', timestamp=time.time())
            self._episode_ids[i] = self._get_episode_id()
            self._step_ids[i] = 0

        return self.env.reset()

    def _step(self, action_n):
        observation_n, reward_n, done_n, info = self.env.step(action_n)
        info_n = info["n"]

        for i in range(self.n):
            if self._recording_policy(self._episode_ids[i]):
                writer = self._get_writer(i)
                if writer is not None:
                    writer(type='step',
                           timestamp=time.time(),
                           episode_id=self._episode_ids[i],
                           step_id=self._step_ids[i],
                           action=action_n[i],
                           observation=observation_n[i],
                           reward=reward_n[i],
                           done=done_n[i],
                           info=info_n[i])
                    # Agents can later call info_n[i]['annotate'](...) to add more things to be visualized
                    info_n[i]['annotate'] = RecordingAnnotator(writer, self._episode_ids[i], self._step_ids[i])
                self._step_ids[i] += 1
            if done_n[i] and self._env_semantics_autoreset:
                self._episode_ids[i] = self._get_episode_id()
                self._step_ids[i] = 0

        return observation_n, reward_n, done_n, info

    def _close(self):
        try:
            super(Recording, self)._close()
        finally:
            failure = None
            for i, writer in enumerate(self._log_n or []):
                if writer is not None:
                    try:
                        writer.close()
                    except Exception as exc:
                        if failure is None:
                            failure = exc
                    finally:
                        self._log_n[i] = None
            if failure is not None:
                raise failure

class RecordingWriter(object):
    """Thread-safe recorder with snapshot isolation and deterministic shutdown.

    Async producers block when the bounded queue is full. A background write
    failure is reported to producers and close(), rather than hanging forever.
    """
    def __init__(self, recording_dir, instance_id, channel_id, async_write=True):
        self.log_fn = 'universe.recording.{}.{}.{}.jsonl'.format(os.getpid(), instance_id, channel_id)
        self.bin_fn = 'universe.recording.{}.{}.{}.bin'.format(os.getpid(), instance_id, channel_id)
        self.log_f = open(os.path.join(recording_dir, self.log_fn), 'w')
        try:
            self.bin_f = open(os.path.join(recording_dir, self.bin_fn), 'wb')
        except Exception:
            self.log_f.close()
            raise
        self.q = queue.Queue(1000)
        self._lock = threading.Lock()
        self._closed = False
        self._failure = None
        self.t = None
        if async_write:
            self.t = threading.Thread(target=self.writer_main)
            self.t.start()

    def _check_failure(self):
        if self._failure is not None:
            raise RuntimeError('Recording write failed: {}'.format(self._failure))

    def _enqueue(self, item):
        while True:
            self._check_failure()
            try:
                self.q.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                if self.t is not None:
                    try:
                        self._enqueue(None)
                    finally:
                        self.t.join()
                else:
                    self.close_files()
            self._check_failure()

    def close_files(self):
        try:
            if self.bin_f is not None:
                self.bin_f.close()
                self.bin_f = None
        finally:
            if self.log_f is not None:
                self.log_f.close()
                self.log_f = None

    def _snapshot(self, obj):
        # VNC frame buffers and info dictionaries can be reused or mutated by
        # the next step. Never hand live references to the background writer.
        if isinstance(obj, np.ndarray):
            if obj.dtype.hasobject:
                raise TypeError('Object arrays cannot be recorded as raw bytes')
            return obj.copy(order='C')
        if isinstance(obj, dict):
            return {key: self._snapshot(value) for key, value in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self._snapshot(value) for value in obj]
        if isinstance(obj, RecordingAnnotator):
            return 'RecordingAnnotator'
        if isinstance(obj, (spaces.VNCEvent, JoystickEvent)):
            return self._snapshot(obj.compile())
        if isinstance(obj, np.generic):
            return obj.item()
        return obj

    def json_encode(self, obj):
        if isinstance(obj, np.ndarray):
            if obj.dtype.hasobject:
                raise TypeError('Object arrays cannot be recorded as raw bytes')
            offset = self.bin_f.tell()
            while offset % 8 != 0:
                self.bin_f.write(b'\x00')
                offset += 1
            obj.tofile(self.bin_f)
            size = self.bin_f.tell() - offset
            return {'__type': 'ndarray', 'shape': obj.shape, 'order': 'C',
                    'dtype': str(obj.dtype), 'npyfile': self.bin_fn,
                    'npyoff': offset, 'size': size}
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, (spaces.VNCEvent, JoystickEvent)):
            return obj.compile()
        if isinstance(obj, RecordingAnnotator):
            return 'RecordingAnnotator'
        raise TypeError('Cannot record object of type {}'.format(type(obj).__name__))

    def writer_main(self):
        try:
            while True:
                item = self.q.get()
                try:
                    if item is None:
                        break
                    self.write_item(item)
                finally:
                    self.q.task_done()
        except Exception as exc:
            self._failure = exc
        finally:
            try:
                self.close_files()
            except Exception as exc:
                if self._failure is None:
                    self._failure = exc

    def __call__(self, **kwargs):
        with self._lock:
            self._check_failure()
            if self._closed:
                raise RuntimeError('Recording writer is closed')
            item = self._snapshot(kwargs)
            if self.t is not None:
                pyprofile.gauge('recording.qsize', self.q.qsize())
                self._enqueue(item)
            else:
                try:
                    self.write_item(item)
                except Exception as exc:
                    self._failure = exc
                    raise

    def write_item(self, item):
        with pyprofile.push('recording.write'):
            line = json.dumps(item, skipkeys=True, default=self.json_encode)
            # Publish referenced bytes before the corresponding JSON record.
            self.bin_f.flush()
            self.log_f.write(line + '\n')
            self.log_f.flush()


class RecordingAnnotator(object):
    def __init__(self, writer, episode_id, step_id):
        self.writer = writer
        self.episode_id = episode_id
        self.step_id = step_id
    def __call__(self, **kwargs):
        self.writer.__call__(type='annotate', episode_id=self.episode_id, step_id=self.step_id, **kwargs)
