# Feature 029 results (Pythia-410m-deduped)

- model EleutherAI/pythia-410m-deduped, Apache-2.0 (Hugging Face API, EleutherAI/pythia-410m-deduped)
- file 911373632 bytes sha256 e7ae132489f63d5d86009a8178a75c7d5d195410d067fca01a3160623e370fae
- params 405334208, eval 512 / cal 512 tokens, peak RSS 3558 MB

- fp16: PPL 3.273 NLL 1.1858
- int4: PPL 4.285 NLL 1.4551 bpw 4.125 artifact 155.71 MB total-model 362.4 MB encode 81.8 s mse 9.684e-06
- dim2-sqrt: PPL 3.842 NLL 1.3461 bpw 4.128 artifact 155.81 MB total-model 362.5 MB encode 247.6 s mse 1.016e-05
- kernel dim2-sqrt-hybrid [3072, 1024] batch 1: 7.05 ms median, peak 0.166096 MB
- kernel int4 [3072, 1024] batch 1: 10.50 ms median, peak 4.469744 MB
- kernel fp32_dense [3072, 1024] batch 1: 3.18 ms median, peak None MB
- kernel dim2-sqrt-hybrid [3072, 1024] batch 64: 86.85 ms median, peak 2.559936 MB
- kernel int4 [3072, 1024] batch 64: 220.98 ms median, peak 5.243888 MB
- kernel fp32_dense [3072, 1024] batch 64: 210.29 ms median, peak None MB
- kernel dim2-sqrt-hybrid [1024, 1024] batch 1: 4.55 ms median, peak 0.0596 MB
- kernel int4 [1024, 1024] batch 1: 3.64 ms median, peak 4.461552 MB
- kernel fp32_dense [1024, 1024] batch 1: 1.05 ms median, peak None MB
- kernel dim2-sqrt-hybrid [4096, 1024] batch 1: 8.51 ms median, peak 0.219344 MB
- kernel int4 [4096, 1024] batch 1: 14.70 ms median, peak 4.47384 MB
- kernel fp32_dense [4096, 1024] batch 1: 4.24 ms median, peak None MB
- kernel dim2-sqrt-hybrid [1024, 4096] batch 1: 17.68 ms median, peak 0.157904 MB
- kernel int4 [1024, 4096] batch 1: 13.64 ms median, peak 17.830896 MB
- kernel fp32_dense [1024, 4096] batch 1: 4.49 ms median, peak None MB
