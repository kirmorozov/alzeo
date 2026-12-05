# pplx-embed v1 0.6B on a DGX Spark (on the CPU)

Perplexity's `pplx-embed-v1-0.6b`, 0.6B in float32 with mean pooling (1,024 dimensions, or the first of them), served by this repo's
own server on the CPU since v1.61.0, on a port of its own (30028) and on 127.0.0.1 alone, answering `/v1/embeddings` in the OpenAI
shape. The proxy on :30001 relays that route with the box's key while the lane runs, so a client keeps one base URL for chat and
embeddings alike. It is a lane beside every lane: its engine never touches the GPU, so it runs beside whichever lane serves, and its
Load stops nothing (its memory is the box's: a lane loaded after it gets a smaller KV cache, or leaves the box less,
[embed-lane.md](../embed-lane.md)). Its licence is MIT.

## One command

```bash
./install.sh --with-embeddings
```

It is installed by default and prepared at its first Load, as the image lane and the video lane are: the cockpit's Load fetches the
model (about 2.4 GB) and pulls the 27B lane's image (already there on a box that has that lane, about 17 GB to download otherwise),
then enables the lane at boot and starts it, while the 27B keeps answering. `--no-embeddings` leaves it out of the run that passes it.
A 64 GB DGX Spark refuses it, as every lane never run on one.

## What the box measured

On the reference box (2026-12-02, the lane's image with its unit's flags, on the ten A725 cores): 736 to 741 tokens/s over 16 texts of
512 tokens, where Hugging Face's text-embeddings-inference, which served the lane in v1.60.0, ran 368 the same day; a question of twelve
words in 0.11 s (TEI 0.05), and 0.23 s in the middle of an indexing; a text of 2,048 tokens in 4.7 s; ready 7 s after its start; 1.1 GiB of its own at the most,
beside the 2.3 GiB of its model's file, which the kernel may take back. Every vector it gives is the int8 one of Perplexity's own ONNX
export: a cosine of 0.99969 at the least (0.99970 one text at a time, 0.99969 in padded batches of eight), 0.99988 at the median, and every text's nearest neighbour the same, its products in bf16 as the lane computes them (0.999999 all in float32) ([the lane's page](../embed-lane.md) has the table).

## What it is good at

Embeddings for an indexing service beside the lane that serves (discussion #69): texts in any of many languages, documents, code, an
index to search with words. It takes no instruction, for queries nor for documents. To search images with words, ask
[Mistral Multimodal Embed 1B](mistral-multimodal-embed-1b.md).

The GPU path is not yet the lane: x42en asked for the lane in discussion #69, with this model, and serves it with llama.cpp on the GPU
of their own GB10, from the F16 GGUF of bowang0911's conversion and with `--override-kv qwen3.attention.causal=bool:false`, their
finding (cosine 0.9994 against TEI with it, 0.58 without, their measures). On the reference box it does not hold yet: a request of
several texts came back with every value null, and a new CUDA context beside the 27B failed at its start with "CUDA error: out of
memory" when the memory was fragmented ([the lane's page](../embed-lane.md) says more).

## In the repo

- [docs/embed-lane.md](../embed-lane.md), the lane's page: its requests and its limits, how its vectors are proved and measured, its
  memory, its cores and its rights, its pins
- [pplx_model.py](../../pplx_model.py), the model, and [pplx-server.py](../../pplx-server.py), its server, on
  [vectors_server.py](../../vectors_server.py)
- [vectors-check.py](../../vectors-check.py) and [pplx-reference.json](../../pplx-reference.json), its proof
- [install-embeddings.sh](../../install-embeddings.sh), its pins (the image by digest, the model at its revision, its files by their
  sha256) and the flags of its unit
