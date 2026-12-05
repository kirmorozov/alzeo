# Mistral Multimodal Embed 1B on a DGX Spark (on the CPU)

Mistral's `Mistral-Multimodal-Embed-1B` (codename Clipstral, 1.24B parameters, published on 2026-11-30) gives texts and
images vectors of one space of 1,024 dimensions: a sentence finds the photos it describes, a photo the photos like it. It is
served by this repo's own server on the CPU, on a port of its own (30030) and on 127.0.0.1 alone, answering
`/v1/embeddings` in the shape of Mistral's API. The proxy on :30001 relays the requests that name it with the box's key. It
is a lane beside the others: it never touches the GPU and its Load stops nothing (its memory is the box's, and three lanes leave
it too little: [embed-lane.md](../embed-lane.md)). Its licence is Apache-2.0.

## One command

```bash
./install.sh --with-clipstral
```

It is installed by default and prepared at its first Load, as the embeddings lane is: the cockpit's Load pulls the 27B
lane's image (already there on a box that has that lane, about 17 GB to download otherwise) and fetches the model (about
2.5 GB), then enables the lane at boot and starts it, while whatever serves goes on serving. `--no-clipstral` leaves it out
of the run that passes it. A 64 GB DGX Spark refuses it, as every lane never run on one.

## What the box measured

On the reference box (2026-12-01, the lane's image with its unit's flags, on the ten A725 cores), ready 7 to 9 s after its
start: a photo in 0.91 s, 1.2 photos/s when indexing, 1,024 tokens/s of texts, a query of 12 words in 0.10 s alone and 0.34 s
in the middle of an indexing, 5.3 GiB of memory loaded and 6.4 at its highest (eight clients at once, four photos of 12
megapixels each). Every vector it gives is the published code's: cosine 0.99999 at least for a text and 0.9999 for an image, on
the lane's reference and on 60 pictures of the box, whose rankings are the same ([the lane's page](../clipstral-lane.md) has
the tables).

## What it is good at

Searching images with words, in any of many languages, and images with an image; sorting them by a few phrases without
training; finding near duplicates. Its card, by its publisher: the best image retrieval of the 14 open models of up to 4B
parameters it compares (80.2 % at rank 1 averaged on six benchmarks, 77.5 for the next, Qwen3-VL-Embedding-2B), and 59.7 % on
XM3600's 36 languages. Documents, OCR-heavy content and code are out of its scope, by the same card: to search texts with
words, ask [pplx-embed](pplx-embed-v1-0.6b.md). It also encodes videos; this lane does not, yet.

## In the repo

- [docs/clipstral-lane.md](../clipstral-lane.md), the lane's page: its requests, its limits, how its vectors are proved and
  measured, its memory, its cores and its rights, its pins
- [clipstral_model.py](../../clipstral_model.py), the model, and [clipstral-server.py](../../clipstral-server.py), its server
- [vectors-check.py](../../vectors-check.py) and [clipstral-reference.json](../../clipstral-reference.json), its proof
- [install-clipstral.sh](../../install-clipstral.sh), its pins (the image by digest, the model at its revision, its files by
  their sha256) and the flags of its unit
