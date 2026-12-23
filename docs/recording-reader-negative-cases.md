# Recording reader negative cases

Use disposable synthetic recordings and a temporary directory. Do not exercise untrusted recordings on a machine with sensitive data.

| Mutation | Required outcome |
| --- | --- |
| Declared observation shape disagrees with payload | Reject before reshape |
| Subarray dtype silently changes dimensions | Reject |
| Sidecar resolves through a symlink outside recording | Reject |
| Declared frame exceeds configured reader limit | Reject before allocating frame |
| Truncated final frame | Report truncation, not successful full replay |
| Unknown metadata fields | Follow documented compatibility policy |

For each case retain generator version, mutation, reader limits, exit status and error text. Include a valid recording as a positive control. This matrix is a proposed regression protocol, not recorded passing results.
