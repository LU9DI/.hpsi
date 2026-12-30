# Pre-registration
- Every round reports the full panel or declares the unmeasured field; never PPL alone or speed alone.
- Speed claims only with a real model, same hardware/protocol, prefill and decode separate, TTFT included.
- Kill: an optimization that improves tok/s while worsening PPL beyond the gate, or improves PPL while destroying decode, does not get in.
- Speculative only with verification by the target model and a measured acceptance rate.
- Cache/prefix only with measured real hit-rate; embedding dedup only if it beats direct in real time.
