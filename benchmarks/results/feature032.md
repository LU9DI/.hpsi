# Feature 032 results (fast encode, Pythia-410m)

- model EleutherAI/pythia-410m-deduped, Apache-2.0 (Hugging Face API, EleutherAI/pythia-410m-deduped)
- CPUs 4, loadavg before [12.62841796875, 3.84130859375, 1.5126953125] after [1.9970703125, 1.978515625, 1.62353515625] (shared VM; same-run ratios are the signal), numpy CPU, cal/eval 512, dim2 moments^0.5 sample 32768 iter 10 group 128 (protocol unchanged)

- moments cal128: old 57.9 s vs fast (pre-transpose + skip head) 47.1 s same-run, max rel diff 0.00e+00; moments cal512 fast 182.1 s
- encode dim2 (incl. decode+MSE): 124.2 s vs 030 historical 332.1 s (INT4 030: 97.0 s, not re-measured)
- PPL512 kernel 3.847 vs 029 dim2 3.842 / INT4 4.285; PPL128 28.057 vs 030 28.021; artifact 155.8 MB bpw 4.128, weight MSE 1.016e-05, kernel dense bytes 0

Profile layer 12 (real moments), seconds:

| linear | normalize | train kmeans++/Lloyd | labels old matmul | labels exact bcast | labels fast | fast agree | fit scales |
|---|---:|---:|---:|---:|---:|---:|---:|
| attention.query_key_value.weight | 0.006 | 0.675 | 2.542 | 1.886 | 0.711 | 1.00000 | 0.041 |
| attention.dense.weight | 0.002 | 0.544 | 0.801 | 0.618 | 0.276 | 1.00000 | 0.014 |
| mlp.dense_h_to_4h.weight | 0.008 | 0.575 | 3.303 | 2.848 | 0.792 | 1.00000 | 0.091 |
| mlp.dense_4h_to_h.weight | 0.008 | 0.605 | 3.897 | 2.852 | 0.936 | 1.00000 | 0.088 |
