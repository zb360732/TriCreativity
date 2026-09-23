# Security and responsible execution

- Credentials belong in environment variables or ignored local configuration, never committed files. Logs and generated EvalScope task configurations may contain endpoint/configuration values: do not publish raw output directories without a separate audit.
- Model-generated code is untrusted. NeoCoder and optional TCE execution checks may run code. Use a disposable, network-isolated container or VM with no secrets and strict resource limits. The provided subprocess timeout is not a security sandbox.
- Live generation and evaluation can incur API fees. The release launch helper only prints its command unless `--execute` is supplied. Begin with one or two items and verify configuration first.
- Pass only task-defined inputs to generation. CreativeMath explicitly supplies the first `k` reference solutions in its prompt; held-out solutions, gold answers on other tasks, and judge labels remain evaluation-only. The TCE state-filtering tests check known prohibited fields.
- Third-party task data and model weights are excluded. Obtain them only through authorized sources and retain their licenses.
- This anonymous release intentionally has no author contact or external issue tracker. Use the conference's anonymous communication channel for review-stage questions.
