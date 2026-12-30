# Feature 018 — Tasks

- [x] T001 Measured synthetic 256/512 prototypes: pair→refit→pair
      −0,89% relative over beam-joint+pair (512x512, 2 stages);
      joint 008 returns the input; 1 stage −0,29% — numbers in the
      spec/analyze
- [x] T002 Spec/plan from the open item in the 016 converge
- [x] T003 `refine_additive_pair_joint` in the codec (FR-002 guard,
      moments 009, refit-only candidate evaluated, 1 stage via
      exact recoding)
- [x] T004 Guard/rate/determinism/validation tests
- [x] T005 Synthetic benchmark + report with caveats
- [x] T006 Converge with real numbers and honest reading
- [x] T007a Synthetic 4096 scale recorded (benchmark ran at the
      default 4096 size; 2-stage gain −0,31% vs beam-joint+pair)
- [ ] T007b Rate-distortion on a real tensor — blocked: D-15 G0
      fixture unavailable
