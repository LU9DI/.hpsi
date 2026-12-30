# Feature 060 — error_metrics relative norm overflow

The rel_diff norm squared its input and overflowed to inf even
when relative_l2 is representable (y ~1e308 against ref ~1 gives
~1,4e308, not inf). Now rel_diff is scaled by its own peak before
the norm; overflow after rescaling is the true magnitude.
G0 remains not approved.
