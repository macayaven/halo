---
title: PiGuard Specialist
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12.12"
app_file: app.py
startup_duration_timeout: 30m
pinned: false
---

# PiGuard Specialist

Deploy this directory as a private Hugging Face ZeroGPU Space with a single
immutable, read-only model volume mounted at `/mnt/piguard`. Set
`PIGUARD_SPECIALIST_ROLE`, `PIGUARD_MODEL_ID`, and `PIGUARD_MODEL_REVISION` to
one of the pairs in `app.py`. The provisioner must check the actual Hub volume
source and revision against those settings before using the Space.

The CPU-only Gradio API `/models` returns the configured model ID, role, and
revision. `/chat` takes one OpenAI chat request object and returns one completion
object. Use an authenticated Hugging Face Gradio client. The calling service
must admit requests against the account's remaining included quota before
submitting to either Space. A call reserves up to 120 seconds on the 1×
ZeroGPU hardware size.

On startup the app copies the immutable BF16 shards to the Space's ephemeral
disk. The GPU worker loads the checkpoint one tensor at a time when the first
chat request gets a lease. An idle worker may reuse those tensors when
ZeroGPU grants it another lease.

The evaluated Jinja template comes from the
[pinned Halo source](https://github.com/whitecircle/halo/blob/14a6ce3199ce22005bd683e8f60c67391637b4bc/jinja-templates/gpt-oss/gpt-oss-harmony.jinja).
The app verifies its SHA-256 before use. The original Unsloth and Apache 2.0
notices are preserved in the template. The inference runtime parses native
assistant action tokens using OpenAI's Harmony library.
