Recording reliability
=====================

The Recording wrapper snapshots NumPy frames and nested action/info containers
before handing them to the background writer. Keyboard, pointer and joystick
events are serialized using their compiled event representation. Each channel
has its own notes record. The binary sidecar is flushed before publishing the
JSON line that references it.

Synchronous environments write inline; asynchronous environments use a
bounded queue with backpressure. Always close the environment in a finally
block to drain the queue. Background write errors surface as RuntimeError
instead of silently terminating the recorder.

Recordings still reflect Universe's real-time asynchronous semantics: an
action and the observation returned by a step are not necessarily causally
aligned. This change does not turn remote environments into deterministic
simulators or guarantee durability after a process or machine crash.

Offline inspection and dataset preparation
==========================================

The standalone reader reconstructs NumPy observations from existing JSONL
recordings and their adjacent binary sidecars. It supports Python 3.8+ and
NumPy without installing Universe's historical runtime dependencies.

.. code:: bash

   python -m pip install numpy
   python universe/recording_reader.py /path/to/channel.jsonl

The command prints the number of recorded steps, missing observations and
terminal steps. For programmatic usage, load recording_reader.py directly
(for example with importlib.util) or import universe.recording_reader in a
working legacy Universe installation. iter_records yields notes, resets,
steps and annotations; iter_steps yields only step records. Both stream
one record at a time and validate array references before reconstruction.

The default decoded array budget is 64 MiB per record; pass max_array_bytes
to the iterator to change it. Corrupt or truncated sidecars are rejected
with a line-numbered error. Recordings may contain private visual data;
only open recordings and sidecars from trusted sources.

The reader preserves recorded step order and missing observations. It does
not infer a missing reset observation, establish action causality, or claim
to produce deterministic environment replay. Those are separate research
problems for asynchronous environments.

Run the standalone tests with:

.. code:: bash

   python -m pip install numpy pytest
   python -m pytest -q tests/test_recording_reader.py

The standalone recording reader also limits each JSONL record to 8 MiB by
default (including the newline); pass ``max_line_bytes`` to ``iter_records``
or ``iter_steps`` to adjust the limit for trusted recordings. Oversized lines
and invalid UTF-8 produce a line-numbered format error.

The reader's summary reports ``unknown_terminal_flags`` separately from
``terminal_steps``. Only explicit JSON boolean true denotes a terminal step;
missing or non-boolean flags are not interpreted as episode boundaries.
JSON numbers overflowing floating-point range are rejected with line numbers.

The command-line reader accepts ``--max-line-bytes`` and
``--max-array-bytes`` to tighten memory limits or handle larger trusted
recordings. Invalid recordings exit with status 1 and a concise error;
invalid limit arguments exit with status 2.
