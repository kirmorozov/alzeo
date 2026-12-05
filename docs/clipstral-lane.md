# The Mistral Multimodal Embed 1B lane: texts and images in one space, on the CPU

Mistral's [Multimodal Embed 1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) (codename Clipstral,
1.24B parameters, Apache-2.0, published on 2026-11-30) gives a text and an image vectors of one space of 1,024 dimensions,
each of norm 1: the dot product of two of them says how near they are, whichever kind each is. A sentence finds the photos
it describes, a photo the photos like it. This lane serves it on the CPU, on a port of its own (30030) and on 127.0.0.1
alone, answering `/v1/embeddings`. It is a lane beside the others, as the [embeddings lane](embed-lane.md) is: it never touches
the GPU and its Load stops nothing. Three lanes leave the box too little memory for it ([below](#memory-cores-and-rights)).

Which of the two to ask: the embeddings lane's pplx-embed for text alone (documents, code, an index to search with words),
this one when images are part of it. The model's card puts documents, OCR-heavy content and code out of its scope.

## Asking it

The request is the one of Mistral's own embeddings API
([docs.mistral.ai](https://docs.mistral.ai/api/endpoint/embeddings), read on 2026-12-01): `input` is a string, an image
chunk, or a list of both. Through the proxy, with the box's key and this model's name:

```bash
curl http://127.0.0.1:30001/v1/embeddings -H @<(printf 'Authorization: Bearer %s\n' "$(cat ~/.config/qwen38/api-key)") \
  -H 'Content-Type: application/json' -d @- <<JSON
{"model": "mistral-multimodal-embed-1b",
 "input": ["a red bicycle against a wall",
           {"type": "image_url", "image_url": "data:image/jpeg;base64,$(base64 -w0 photo.jpg)"}]}
JSON
```

The answer is OpenAI's shape: one vector an input, in order, and the tokens counted (an image's are its 28-pixel cells).
A string that is itself a `data:` URL of an image is that image, for the clients whose `input` holds strings alone (OpenAI's
SDK, LiteLLM). What it takes and what it refuses:

| | |
|---|---|
| images | PNG, JPEG, WebP and GIF (its first frame), inside the request, in base64: an `http` URL is refused, the lane reaches no network. A file of 20 MiB, 50 million pixels and 65,535 on a side at most, read in its header before any of it is decoded; turned as its EXIF says, as a viewer shows it. A gray one of 16 bits is brought to 8 |
| texts | any language, up to 8,192 tokens each (a longer one is a 400 that says its length: cut silently, it would be indexed without its end). A text is words alone: `</s>` or `[INST]` inside one is read as the characters they are |
| a request | 2,048 inputs, 300,000 tokens of text, 256 images and 64 MiB at most, and what this box computes in 10 minutes, as the lane estimates it from its measures (22 texts of 8,000 tokens are refused). One input is one vector: a text and an image are not read together |
| `encoding_format` | `float`, or `base64` (little-endian float32), the one OpenAI's SDK asks for |
| `dimensions`, `output_dimension`, `output_dtype` | 1024 and `float`, which is what the model makes: anything else is a 400, never an approximation |

Batches of two requests take turns in the order they came, and a request of one short batch of texts (256 tokens at most)
passes between two layers of whatever is computed, so that a query waits for a layer of an indexing job and not for its
batch, nor for the job. A request whose client left is not computed to its end, through the proxy too. One thread computes them, and one
image is decoded at a time, from the part of its file its pixels need: its metadata, which some decoders read at any cost,
does not reach them.

## Through the proxy, by its name

The proxy (v6.66) sends a `/v1/embeddings` request to this lane when its `model` names it (`mistral-multimodal-embed-1b`,
`mistralai/Mistral-Multimodal-Embed-1B`, `clipstral`), and every other request where it went before, to the embeddings lane
while it runs. A request that names it while it is stopped is a 404 `model_not_found`, never another model's vectors: two
models' vectors are of two spaces, and an index queried in the wrong one answers nonsense with no error; while it starts or
stops it is a 503 to try again. The requests of `/v1/embeddings` in flight hold 128 MiB at most, so that an indexing job leaves
the others' room: past it, a 503 to try again. The box's key is checked as on every client route and goes no further;
programs on the box reach the lane on its own port, with no key.

## Why a server of this repo's own

No engine serves this model: TEI, vLLM and SGLang were read on 2026-12-01. Its repository ships its code, 935 lines of
Python that transformers runs on the machine with `trust_remote_code=True`. That code is not run here.
[clipstral_model.py](../clipstral_model.py) is this repo's module, written from the model's configuration, its weights'
names and shapes and its published description, and [clipstral-server.py](../clipstral-server.py) its server, standard
library but for torch, tokenizers, safetensors and Pillow. They run in the 27B lane's SGLang image, on its torch, so a box
that has that lane has nothing more to download than the model.

The vectors are proved, not assumed. The published code was run once, in a container with no network, no rights and no
GPU, in float32. Against it, this module in float32: the same tokens, texts' vectors equal to the last bit, the pixels of 64
sizes of image within 9e-7, images' vectors of cosine 1.000000. What the published code gave for a few texts and images is
kept in [clipstral-reference.json](../clipstral-reference.json), and `./install-clipstral.sh` ends by asking the lane for
the same and comparing ([vectors-check.py](../vectors-check.py), which anyone can run against a lane that serves): a
cosine of 0.9999 at least for a text, 0.9995 for an image.

## Installing, loading, removing

It is installed by default and prepared at its first Load, as the embeddings lane is: a plain `./install.sh` puts its unit
in and downloads nothing for it. Its first Load from the cockpit pulls the 27B lane's image (already there on a box that
has that lane, about 17 GB to download otherwise) and fetches the model (about 2.5 GB), then enables the lane at boot and
starts it, with no sudo, while whatever serves goes on serving. `./install.sh --with-clipstral` installs it whole now and
proves it, `--no-clipstral` leaves it out of the run that passes it. A 64 GB DGX Spark refuses it, as every lane never run
on one.

```bash
./prepare-lane.sh clipstral         # the image and the model, with no sudo (the cockpit's first Load runs it)
./install-clipstral.sh --uninstall  # its unit, its container and its code; the model and the image stay, said
```

## Memory, cores and rights

Its container is capped by its cgroup (`--memory` and `--memory-swap` equal) and pinned to the ten A725 cores
(`--cpuset-cpus 0-4,10-14`), never the X925 the text engines' busy threads run on. It decodes images its clients send, so
it is given little: a read-only file system, every capability dropped but the one to read a cache whose files are its
owner's only (`DAC_OVERRIDE`), no new privileges, no GPU, no key of the box; what it can read is its code and its model's
folder, not the Hugging Face cache beside it, whose root holds an account's token. `CLIPSTRAL_MEMORY`, `CLIPSTRAL_CPUS`,
`CLIPSTRAL_THREADS` and `CLIPSTRAL_PRODUCTS` are the pins of `install-clipstral.sh`; `CLIPSTRAL_PORT` moves its port, which the
proxy and the cockpit read in its unit.

Its memory is the box's, 4.6 to 5.0 GiB: a lane loaded while it runs gets a smaller KV cache, or leaves the box less. It starts with
12 GiB of memory available at least (its cap, rounded up, and the 3 GiB under which the cockpit and the proxy stop the generations
that run), waits 30 s for them, then stays failed with the reason on its card and in its journal. It does not start beside the flash
lane, Nemotron 3.5 Super VL, Kolibri-1 in FP8 or Qwen4 35B-A3B, which leave the box 6.9 to 13.5 GiB under their longest prompts, nor
while the box boots one of the last three, and their Load stops it first. The embeddings lane's page has [the measures of
both](embed-lane.md#memory-capped-by-its-cgroup-pinned-to-the-a725-cores) beside three text lanes.

Its own pages were 6.0 GiB at the most, with eight clients at once and four photos of 12 megapixels each. Started with its model out
of the page cache, its cgroup counts the 2.6 GiB of the file it reads as well and goes to its cap, where the kernel takes those pages
back: no request failed (measured on 2026-12-01).

## Measured on the box

On the reference box (ASUS Ascent GX10, 2026-12-01), in the lane's image with its unit's flags, the ten A725 cores at their
work and nothing else running. The last column is everything in float32, as `--products fp32` computes it.

| | the lane, its products in bf16 | all in float32 |
|---|---|---|
| ready after its start | 7.3 s, 8.6 s with its weights out of the page cache | 7.4 and 8.7 s |
| ready after its installed unit's start | 8.9 s, 12.5 and 15.9 s while the other embeddings lane starts too | |
| a text of 12 words | 103 ms | 137 ms |
| indexing texts of 45 tokens, 32 a request | 960 tokens/s, 21 texts/s | 313 tokens/s, 7.0 texts/s |
| indexing texts of 173 tokens, 32 a request | 1,024 tokens/s, 5.9 texts/s | 338 tokens/s, 2.0 texts/s |
| one text of 5,566 tokens | 14.9 s | 25.6 s |
| one photo (a JPEG of 1024x768) | 0.91 s | 2.15 s |
| indexing photos, 8 a request | 1.2 photos/s | 0.50 photo/s |
| one JPEG of 49 megapixels | 2.3 s | 4.0 s |
| a text of 12 words during an indexing of texts | 0.34 s, 0.38 at most | not measured |
| memory, loaded and at its highest | 5.3 and 6.4 GiB | 5.3 and 6.2 GiB |

**The bf16 instructions, for the products alone.** The A725 multiplies bf16 matrices several times as fast as float32 ones. The
lane's matrix products go through those instructions, which round what they read on the way in, and everything else stays
in float32. On 60 pictures of this box (photos, textures, drawings, screenshots) and 48 phrases, against the same code
all in float32:

| | 60 pictures | cosine of a picture, least and median | of a phrase, least | the same best picture for a phrase | the same nearest picture for a picture |
|---|---|---|---|---|---|
| **products in bf16 (the lane)** | 68 s | 0.9999 and 1.0000 | 0.99999 | 100 % | 100 % |
| oneDNN's own switch (`DNNL_DEFAULT_FPMATH_MODE=BF16`) | 68 s | 0.9726 and 0.9984 | 0.99999 | 92 % | 83 % |
| the whole model in bf16, the checkpoint's type | 365 s | 0.9958 and 0.9997 | 0.99966 | 100 % | 95 % |
| all in float32 | 155 s | 1 | 1 | 100 % | 100 % |

oneDNN's switch rounds the first convolution too, the one that reads the pixels, and that one alone moves the vectors
(cosine 0.9955 at the least with it and nothing else, 0.99997 with every product and not it, on 19 of them, the ten hardest
included).

**A query among an indexing.** A batch of texts is 4,096 tokens, 3.6 s, and 4 images, 3.2 s: smaller ones cost throughput (957
tokens/s at 1,024, 1,047 at 2,048, 1,131 at 4,096, texts of 45 tokens). So the batches stay, and a short text passes between two layers of
them: 0.34 s during an indexing, where it waited 3.5 s for the batch to end.

## The pins

| what | pinned |
|---|---|
| the model | `mistralai/Mistral-Multimodal-Embed-1B` at `4d0e936674cff0439f1727058fcf98fc15066090`, its weights (`model.safetensors`, 2,483,290,508 bytes) and its tokenizer by their sha256 |
| the image | the 27B lane's, `lmsysorg/sglang@sha256:02dea624...` (v1.0.0, torch 2.14.1) |
| the code | this repo's, a copy in `~/.config/qwen38/clipstral/` in a folder named by its content, which the unit names |

`check-pins.sh` asks the Hub about them every day.

## Limits

- **No video.** The model encodes videos too (16 frames, a four-layer encoder of its own); this lane does not, yet.
- **One input, one vector.** A text and an image are not encoded together. The card's own advice is late fusion: average the
  two vectors.
- **On the CPU.** A GPU engine would contend with generation, and a new CUDA context beside a lane that serves can fail at
  its start ([the embeddings lane](embed-lane.md#the-gpu-path-not-yet) measured both on this box).
