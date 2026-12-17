# Experiment results

Best by MRR: **hash-char / fixed size=400 overlap=60** (recall@k=1.0, MRR=0.964).

| embedder | strategy | size | overlap | recall@k | MRR | span acc. | failed ids |
|---|---|---|---|---|---|---|---|
| hash-char | fixed | 400 | 60 | 1.0 | 0.964 | 0.929 | - |
| hash-char | fixed | 800 | 100 | 1.0 | 0.964 | 0.929 | - |
| hash-char | sentence | 400 | 0 | 1.0 | 0.964 | 0.929 | - |
| hash-char | paragraph | 400 | 0 | 1.0 | 0.964 | 0.929 | - |
| hash-word | sentence | 400 | 0 | 1.0 | 0.946 | 0.857 | - |
| hash-word | paragraph | 400 | 0 | 0.929 | 0.929 | 0.857 | q04 |
| hash-word | fixed | 800 | 100 | 1.0 | 0.917 | 0.857 | - |
| hash-char | fixed | 200 | 30 | 1.0 | 0.893 | 0.929 | - |
| hash-word | fixed | 400 | 60 | 1.0 | 0.863 | 0.857 | - |
| hash-word | fixed | 200 | 30 | 0.929 | 0.798 | 0.857 | q04 |
