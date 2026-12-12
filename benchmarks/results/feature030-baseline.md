# Feature 030 results (whole-model kernel inference, baseline)

- model EleutherAI/pythia-410m-deduped, Apache-2.0 (Hugging Face API, EleutherAI/pythia-410m-deduped)
- file 911373632 bytes sha256 e7ae132489f63d5d86009a8178a75c7d5d195410d067fca01a3160623e370fae
- encode s {'int4': 96.95171323900013, 'dim2': 332.13754098200025}, CPUs 4, numpy CPU, head/embeddings FP32 in all variants (dense baseline is FP32-from-FP16, not pure FP16)

- dense: decode 2.62 tok/s (382 ms/token, 32 tokens, prompt 6195 ms) | prefill 2.6 tok/s (128 tokens) | PPL128 19.393 | resident 1621 MB | peak RSS 2347 MB
  generated: ' was not until the mid-nineteenth century that the steam engine was invented. The first steam engine was invented by Thomas Edison in 1878.\n\n'
- int4: decode 0.79 tok/s (1265 ms/token, 32 tokens, prompt 7070 ms) | prefill 2.5 tok/s (128 tokens) | PPL128 27.614 | resident 569 MB | peak RSS 799 MB
  generated: ' was not until the early nineteenth century that steam was introduced to the world. The first steam engine was designed by the French engineer Pierre-Louis-Marie-L'
- dim2: decode 0.97 tok/s (1035 ms/token, 32 tokens, prompt 6215 ms) | prefill 3.8 tok/s (128 tokens) | PPL128 28.020 | resident 569 MB | peak RSS 800 MB
  generated: ' is not until the mid-twentieth century that the first modern steam engine was built.\n\nThe first steam engine was built in England in 1859,'
