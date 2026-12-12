# Feature 031 results (Pythia-1.4b-deduped, streaming)

- model EleutherAI/pythia-1.4b-deduped, Apache-2.0 (Hugging Face API, EleutherAI/pythia-1.4b-deduped)
- shards {'model-00001-of-00002.safetensors': {'bytes': 4987196512, 'sha256': '2028d298292889346e9bf81a1bc9797d061045eb6edac97615c9d8f1ea028871'}, 'model-00002-of-00002.safetensors': {'bytes': 671429088, 'sha256': '19f03c7b141305f4617336d2c6082df7dc5919d47adb07a7950f21fd8daf8272'}}
- moments 788.6 s, encode s {'int4': 332.3492949280003, 'dim2': 873.5376119580001}, CPUs 4, loadavg before (1.12060546875, 1.3115234375, 1.498046875) after (1.2958984375, 1.51953125, 1.52685546875) (shared VM; same-run ratios are the signal), numpy CPU, embeddings/head FP16 resident in compressed variants, dense = streaming PPL-512 only (decode not measured)

- dense: PPL512 2.895 (784.4 s streaming) | peak RSS 1988 MB
- int4: PPL512 3.440 | decode 0.19 tok/s (5128 ms/token, prompt 26805 ms) | prefill 0.7 tok/s | PPL128 17.552 | resident 1038 MB | peak RSS 1447 MB | artifact 622.9 MB bpw 4.125
  generated: ' was not until the eighteenth century that the steam engine was widely used. The first steam engine was invented by the English engineer John Ericsson in 1717.\n'
- dim2: PPL512 3.180 | decode 0.29 tok/s (3427 ms/token, prompt 16534 ms) | prefill 1.7 tok/s | PPL128 14.461 | resident 1038 MB | peak RSS 1370 MB | artifact 623.0 MB bpw 4.126
  generated: ' was not until the middle of the nineteenth century that the steam engine was widely used. The first steam engine was built in 1820 by the French engineer, Claude'
