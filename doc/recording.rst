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
