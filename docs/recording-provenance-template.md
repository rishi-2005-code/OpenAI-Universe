# Recording provenance template

Complete for each newly generated environment recording. Do not include credentials or raw private desktop content.

| Field | Value |
| --- | --- |
| Repository commit and environment version | |
| Python and dependency versions | |
| Environment ID and reset seed | |
| Action source and observation format | |
| Recording checksum (SHA-256) | |
| Frame count and termination reason | |
| Reader limits and replay command | |
| Expected and actual replay outcome | |

Record wrapper order and any nondeterministic sources. Matching file hashes establishes identity, not reproducible behavior across platforms. Note skipped frames, unsupported codecs or unavailable upstream services explicitly.
