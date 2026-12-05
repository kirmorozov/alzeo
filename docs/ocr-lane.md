# The OvisOCR3 lane: documents read on the GPU, beside the lane that serves

ATH-MaaS's [OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3) (0.8B parameters built on Qwen3.5, Apache-2.0) reads a page
as Markdown: its text in reading order, its tables, its formulas in LaTeX, each block placed on the page, and the values of
fields named in advance. This lane serves it on this box: PDFs, scans and photos, page by page, in the cockpit's OCR view and
on Mistral's `/v1/ocr` route through the proxy. Nothing leaves the box.

It is a lane beside the others, as the [embeddings lanes](embed-lane.md) are: when the box holds both, its Load stops nothing,
and the lane that serves keeps serving, so a document read here can go to the agent at once. Unlike them it runs on the GPU,
with a share of the memory of its own that its unit fixes, and when the box does not hold both it reads in its turn
([below](#beside-the-lane-that-serves-or-in-its-turn)).

## Reading a document in the cockpit

The OCR view (Create, under Transcription) takes PDFs and pictures (PNG, JPEG, WebP, TIFF), several at once: dropped, picked,
pasted (Ctrl+V), or taken with a phone's camera. Each is read as soon as it is dropped, one document at a time; its pages
come back one by one, each shown beside what was read on it, its blocks outlined on the page. What to read:

| Mode | What comes back |
|---|---|
| Document | Text, tables and formulas, each block placed on the page (the default) |
| Markdown | The page as one Markdown text |
| Text only | The words alone, in reading order |
| Formulas | The formulas of the page, in LaTeX |
| Fields | The values of the fields you name (an invoice number, a date, a total), as JSON |

Pages are counted from 1 there ("1-3, 7"). A page copies as Markdown; a document downloads as `.md` or `.json`, each table as
`.csv`; Save for the agent writes the document's Markdown to `~/ocr/<name>.md` on the box (read and write for you alone, never
replacing a file), for the agent to read. What a model wrote is shown as text and as the few tags a page needs (headings,
lists, tables), built by the page node by node: never as HTML of its own, and a cell a spreadsheet would run as a formula
(`=`, `@`, `+` or `-` before anything but a number) is written with a quote first in the CSV.

The cockpit relays each document to the lane on loopback: two documents at once at most from every browser together (their
bodies are held while they are read), the next one waiting its turn.
The lane itself reads two documents at a time from every client together, the cockpit's and the API's: a third is a 429 with
`Retry-After: 15`, answered once its body is read and dropped (none of it kept, 120 s at most); a body over the limit is a 413
with nothing read and the connection closed; a request with a Transfer-Encoding is refused before anything is read; a body
that sends nothing for 60 s is a 408. A
container that draws a document's pages and gives nothing for 60 s
(a call of PDFium that never returns) is stopped, and its document ends with a 500 that says so. A container ends with its
document, and with the lane when it stops (SIGTERM), and the unit removes any `qwen38-ocr-pages-*` left at its start and stop.

## Asking it

Mistral's OCR API ([docs.mistral.ai](https://docs.mistral.ai/api/endpoint/ocr), read on 2026-12-02): `document` is a PDF or
a picture, as a `data:` URL. Through the proxy, with the box's key:

```bash
python3 -c 'import base64, json, sys; print(json.dumps({"model": "ovisocr3", "document": {"type": "document_url",
  "document_url": "data:application/pdf;base64," + base64.b64encode(open(sys.argv[1], "rb").read()).decode()}}))' invoice.pdf \
  | curl -sS http://127.0.0.1:30001/v1/ocr -H @<(printf 'Authorization: Bearer %s\n' "$(head -1 ~/.config/qwen38/api-key)") \
      -H 'Content-Type: application/json' --data-binary @- \
  | python3 -c 'import json, sys; [print(p["markdown"]) for p in json.load(sys.stdin)["pages"]]'
```

A picture is `{"type": "image_url", "image_url": "data:image/png;base64,..."}`. On the box itself, the lane answers on
127.0.0.1:30032 with no key. LiteLLM's proxy sends `/ocr` as a multipart form, its file as `file`: the lane takes that form too.

What a request may hold:

| Field | |
|---|---|
| `document` | `document_url` (a PDF) or `image_url` (PNG, JPEG, WebP, TIFF), a `data:` URL: 64 MiB at most. A URL of the network is refused: the lane reaches none |
| `pages` | numbers from 0, or a string such as `"0,2-4"`; every page when it is left out, 1,000 at most |
| `table_format` | `markdown` or `html`: the tables come apart from the text, in `tables`, named in its Markdown as Mistral's API names them (`[tbl-0.md](tbl-0.md)`); a table whose cells span rows or columns stays in HTML |
| `extract_header`, `extract_footer` | the page's header and footer apart, in `header` and `footer` |
| `mode` (this lane's) | `document`, `markdown`, `text`, `formula` or `fields`, as above |
| `fields` (this lane's) | with `mode: "fields"`, the names of up to 100 fields to read |
| `stream` (this lane's) | `true`: the pages as server-sent events, each when it is read (below) |
| `include_page_image` (this lane's) | `true`: each page's picture as the lane read it, in the stream |
| `include_blocks` (this lane's) | `false` leaves the blocks out |

Mistral's annotation fields (`bbox_annotation_format`, `document_annotation_format` and their kin) are refused with the
reason: `mode: "fields"` is this lane's way to extract values.

The answer is Mistral's: `pages`, each with its `index`, `markdown`, `images` (the pictures of the page, placed, without their
pixels), `tables`, `header`, `footer` and `dimensions`; `model` and `usage_info` (`pages_processed`, `doc_size_bytes`). Each page
adds what this lane knows: `blocks` (each block's kind, category, content and place on the page, in its pixels), `fields` in
the fields mode, `truncated` when the model's answer reached its length, `seconds` and `tokens`. A page that could not be read
is named in `errors`, with its index and why, and the others come back; `document_pages` says how many pages the document has.

With `"stream": true` the answer is a stream of events, `data: {...}` lines: `drawn` (a page drawn, and its picture with
`include_page_image`), `page` (a page read, as above, or its `error`), `done` (the usage and the errors), or `error` (the
document refused). A client that leaves ends the document: the pages not read yet
are not read.

Without `stream`, the answer comes once the whole document is read, within 2 hours: past that the lane stops the document and
answers a 504 that says to send `stream` (the proxy waits two minutes longer for that answer). While the lane starts or
restarts, `/v1/ocr` is a 503 with `Retry-After`; stopped, a 404 that says how to load it. `/ocr` without `/v1` (LiteLLM's form)
is the same route, behind the same keys.

## How a document is read

Three parts, each with what it needs alone:

- **The pages are drawn in a container of their own.** For each document the front starts `ocr_pages.py` in SGLang's image,
  with no network, a read-only file system, every capability dropped, an unprivileged user, 3 GiB of memory, 64 processes and
  four of the A725 cores: PDFium (Chrome's PDF library, through pypdfium2, a wheel pinned by its sha256) draws a PDF's pages
  at 200 dpi, Pillow opens a picture; each page goes out as a JPEG of 8.3 million pixels at the most. A page that takes more
  than 30 s is given up, a PDF locked by a password is said so, a picture of more than 150 million pixels is refused, each of
  its images (a TIFF's frames too) checked before it is decoded. What a
  crafted file can do there ends with that container, and the engine only sees the pictures it drew.
- **The engine reads the pictures.** SGLang 1.0.0 serves the model on 127.0.0.1:30034, eight pages at once, with the prompts
  the model was trained with, read from its own folder (`prompts/`). Its share of the memory: its weights, a KV cache of
  131,072 tokens and one state of its linear-attention layers for each page read at once. It keeps no prefix cache:
  no page shares one with another, its picture coming first, and SGLang would otherwise fit those states to about half of
  the memory left.
- **The front speaks Mistral's API.** This repo's `ocr-server.py`, standard library alone, on the host: it checks the request,
  sends each page to the engine as it is drawn, holding at most the pages read at a time (the drawing waits for a place),
  and turns the model's answer into Markdown, tables, formulas, blocks and fields.

## Installing, loading, removing

A plain `./install.sh` puts its unit on the box; its first Load from the cockpit (Lanes, OvisOCR3) pulls SGLang's image
(16.8 GB to download, 38.5 GB on the disk, nothing on a box that has the 27B lane's image, the same digest), fetches the model (1.7 GB) and the PDF reader (4 MB), then enables the lane at boot and starts it.
`./install.sh --with-ocr` installs it whole at once and proves it reads (a page of known text, written as a PDF by
`ocr-check.py`); `./install.sh --no-ocr` leaves it out, and `./install-ocr.sh --uninstall` removes it (the model and the image
are kept, and said).

## Beside the lane that serves, or in its turn

Its Load starts it beside the lane that serves when the box has the room it starts with (OCR_ROOM_GIB, what it holds and the
3 GiB under which generations are stopped). Otherwise its Load stops that lane first, as one of its steps, and says why:

- the lane leaves the box too little at its lowest (the flash lane 6.9 GiB, Nemotron 3.5 Super VL 9.1, Kolibri-1 in FP8 10.9,
  the Qwen4 35B-A3B lane 13.5 under 24 agents, under their longest prompts: what MemAvailable says while they rest is more), or
- the box has less memory available than that room now (another program, or a lane beside, holds it).

In its turn its Load does not enable it at boot: the box boots its boot lane alone, as before. Nothing restarts by itself.
Once the documents are read, the OCR view offers to load that lane again (or the boot lane, when
no text lane serves); that Load stops the OCR lane first when the two do not fit: the lane leaves the box too little (Super VL,
Kolibri-1 in FP8, Qwen4 35B-A3B; the flash lane sizes itself by what is left instead), or this browser's Load of the OCR lane stopped it for
want of room. Another browser does not know the last: its Load says that the OCR lane keeps its memory, and to stop it first.

Its unit's head holds the same outside the cockpit (a boot, `systemctl start`): it does not start beside one of those four lanes,
nor while the box boots one whose share of the memory is fixed (Super VL, Kolibri-1 in FP8, Qwen4 35B-A3B, enabled and not yet up), and says
so in the lane's card; one stopped since the box booted, as its Load stops it, is no longer on its way.

## Memory beside the lane that serves

Measured on the reference box on 2026-12-02 from 20:30 to 20:59, beside the 27B as v1.61.0 serves it (SGLang 1.0.0,
its unit's own flags, 1M window), 24 agents x 4 turns against it, the lane reading eight pages at once beside it, nothing else running:

| | measured |
|---|---|
| what the lane takes | 10.7 GiB once ready beside the 27B (11.3 alone), 12.4 GiB at its peak, eight pages read at once (the lane's own share, same engine and image whatever serves beside: measured 2026-12-02 at 12:34) |
| the box, at its lowest, the 27B under the agents then the lane reading beside it | 6.50 GiB available (19.05 with the 27B alone under the agents) |
| its start | 77 s beside the 27B, 77 s alone; its unit asks for 16 GiB available first (OCR_ROOM_GIB) |
| the 27B under 24 agents x 4 turns | 103.4 tok/s alone (first token p50 53.1 s), 41.7 tok/s with the lane reading beside it (first token p50 116.5 s), 0 errors in both |
| reading beside the 27B under that load | 0.22 pages a second, eight at a time (0.67 alone), no error |
| the 27B loaded after the lane | ready in 236 s, a KV pool of 950,869 tokens (1,093,180 alone); the box at its lowest 17.68 GiB |

A 27B loaded while the lane runs has a smaller pool, and the proxy refuses a prompt past 92 % of it: 874,799 tokens for 950,869,
above the worst cases of the Claude Code settings [clients.md](clients.md) gives for the 1M mode (709,000 with `700000`, 756,000
with `529000` and a `max_tokens` of 250,000): the budgets hold (decision 1676). When the two work at once, though, the 27B loses
about 60 % of its throughput under a load of agents, and the lane reads at a third of its speed alone.

A text lane started while the OCR lane runs passes the box's start guard (`engine-preflight.sh`), which tells the OCR
engine from what a dead engine left by docker's answer: while docker does not answer (a pull, a prune), the text lane waits
for it a minute at most, and does not start if it still does not answer; its Load can be done again once the pull is over.

## Measured on the box

The 40 pages of the bench (30 clean, 10 degraded scans) read on 2026-12-02 by OvisOCR3 against the other OCR models of
2026-12: text, numbers, table cells, formulas, pages per second. The only one with every invoice and table cell exact, the best of
them at formulas (0.9535), 0.01 % of characters wrong on clean text and 0.02 % on scans (GLM-OCR and PaddleOCR-VL made 0 on the scanned text),
and twice LightOnOCR-2's pages a second at 32 pages at a time (1.10 against 0.58). granite-docling, measured on 2026-12-03, made
2.8 % of characters wrong on the text and failed the invoices, and is level with it at formulas (0.9561).

## The pins

`install-ocr.sh`: the model at revision `5b252386` (its weights and tokenizer by their sha256, its small files by their git
oid, read from the Hub's API), SGLang's image by the digest of its v1.0.0 tag, and pypdfium2 5.15.2's wheel for aarch64 by
its sha256 (PDFium build 159.0.8149). The repository's Python (`document_crosspage.py`) is not fetched nor run.

## Limits

- One document holds 1,000 pages at the most, and 64 MiB.
- Office files (Word, Excel, PowerPoint) are not read: save them as PDF first. A HEIC photo: save it as JPEG.
- The model can misread small, blurred or skewed text, dense layouts, complex formulas and long tables, as its card says:
  read what matters against the page.
