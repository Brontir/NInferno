# The local page: ninferno-ui

`ninferno-ui` is a small web page, served from your machine, to pick, download and run models on
its GPUs. It starts `ninferno-serve` processes for you, one per model and GPU, with the settings
measured for that GPU.

```bash
ninferno-ui
```

Once it listens, it opens `http://localhost:8090` in the desktop's default browser:

| Where it runs | What opens the page |
|---|---|
| WSL 2 on Windows | the Windows default browser (`wslview`, else `cmd.exe /c start`) |
| A Linux desktop (`DISPLAY` or `WAYLAND_DISPLAY` set) | `xdg-open` |
| A server with no display | nothing: the address is printed; over SSH, forward the port |

## Your first model

1. Open **Find** and search for the model (for Qwen4: `Qwen4-35B-A3B`), then pick its repository
   on the left (unsloth's `-GGUF` repositories hold the quantizations measured here).
2. The table on the right lists the repository's quantizations: size, **On disk** (✓: already
   downloaded), **Fits** at the context × requests you ask for (yes, tight, no), the quality loss
   (the plan's KLD estimate, once that quantization is planned on its own), and the context and
   speed each leaves on your GPU. **★** marks the largest quantization that fits this card at the
   context and the number of parallel requests you ask for; the one selected at first is the one
   already on disk, else the ★ one. Set those two first: the pick follows them. The rows come at
   once from the page's own plan, marked as a first estimate, and `ninferno-serve`'s plan (tens of
   seconds for a whole table) replaces it when it answers; every plan is kept for the session.
   An image projector (`mmproj-*.gguf`) is one line under the table, not a row: the start
   downloads it with the model when it needs it. For Qwen4 on a 16 GB card, ★ marks `UD-IQ2_S`
   (0.1.0-beta.3's plan on an idle RTX 4070 Ti SUPER under Linux: about 78K tokens of context at
   one request; `UD-IQ2_M` would keep about 31K). The quant measured on 16 GB cards is
   `UD-IQ2_XXS`: about 137K by the same plan, 185K at a real start, and the only one of them with
   a measured speculation pair. Choose it for the measured speed, as the
   [README's table](../README.md#qwen4-35b-a3b) says, or keep ★ for two more bits.
3. Leave the generation speed-up (speculation) on **Auto**, and **Activations** on Auto, then
   **Download**. **Downloads** shows the progress.
4. The model then appears under **My models**: **Run** it. The first start converts it once; after
   that it starts from the converted file, and the page deletes the download it no longer needs
   (`--keep-originals` keeps it). For Qwen4 `UD-IQ2_XXS` on an RTX 4070 Ti SUPER machine the
   conversion took 2 min 18 s and the first answer came 3 min 45 s after **Run**; until the
   download is deleted the disk holds both (about twice the download).
5. Chat with it in the **Chat** tab, or point another app at it
   ([connect a chat client](serving.md#connect-a-chat-client)). Each model the page starts serves
   the OpenAI API on this machine only, at `http://127.0.0.1:PORT/v1`: the port is on the model's
   line in its GPU card (`:8100` for the first model, the next free port for the next; hover it for
   the address). From another machine, use the page's own address instead,
   `http://HOST:8090/chat/ID/v1` (ID: the number in the chat window's address, `/chat/ID/`), with
   the access key (see `--listen` below).

## What the page does

- **GPUs:** each card's memory, load, temperature and power, and the models running on it.
- **My models:** the models downloaded or converted on this machine, ready to start, with their
  family (Qwen3.8, gpt-oss, Gemma 4: the name, not the engine's architecture id) and marks: the eye
  takes images, ⚡ has a speed-up drafter (answers come faster, the text is the same). A model's
  **original** is the downloaded source files kept beside the converted model: it runs without
  them, and deleting them (per model, or **Delete originals…** for all) frees that space after a
  confirmation naming the size and the file count; if an engine update needs a new conversion,
  its start downloads them again. "Model from
  disk" starts a GGUF file or a Hugging Face checkpoint folder already on this machine (converted
  on the first start), after the converter's rule set says the engine runs it. A converted hub
  model whose branch has moved on the hub since (its download removed or still in the cache) is
  marked "newer weights on the hub", and a popup asks once per new commit. It still starts from
  its converted weights; nothing downloads by itself. The choices:
  - **Keep these:** treat them as valid from now on (no mark until the branch moves again).
  - **Download new:** download and convert the new commit in the background, beside the old
    conversion. A model running on the old conversion restarts on the new one once, when it has no
    request in flight; then the old conversion is deleted. If the new one does not start, the
    model starts on the old one once more and the update ends, saying why; nothing is retried.
  - **Later:** ask again at the next new commit.

  The hub is asked directly, at most hourly per model, never with `--offline`. At start the page
  also lists the catalog's repositories on Hugging Face (their files, sizes and GGUF headers),
  unless `--offline`.
- **Find:** Hugging Face search by downloads, likes, update or trend, with a mark for what
  NInferno runs (the converter's rule set, [weight conversion](weight-conversion.md): runs, a
  drafter, needs a token, or not supported with the reason). The list shows as soon as the hub
  answers; the catalog's marks (★, "tested") follow when it is planned for the GPU, and that plan
  is kept on disk (`<hub cache>/ninferno-ui/catalog-plan-*.json`, by GPU and version) so the next
  start shows it at once. Open models need no token. A gated repository (its owner requires
  accepting the license on Hugging Face and a read token, or the hub answered 401/403) shows what
  it needs where it is picked: the license page, a field for a read token (saved where
  `hf auth login` keeps it, and one that login saved is used as it is; a token from `$HF_TOKEN` is
  changed there) and, where unsloth publishes an open copy, a button to open it. Each
  repository's quantizations come with their size and the context, concurrency and speed they
  leave on your GPU. The speeds are the engine's estimates from the card's and the
  model's facts ([Configuration choice](maintainer/configuration-choice.md)), not measurements.
  Under the pick, "Engine's choice" says which KV cache, activations and state a start would take
  when you leave them automatic, and "What another value would change" lists, for every other
  value, the context each stream keeps, decode, prefill, a typical request's time, the accuracy
  (KLD) and why it was not chosen.
  Qwen4 35B-A3B (`unsloth/Qwen4-35B-A3B-GGUF`): every quantization is two files, and the second
  (about 11.5 GB) is the engram table, which a start keeps in pinned system RAM, not on the card.
  The size column is the download (both files: UD-IQ2_XXS 23.4 GB, UD-IQ3_XXS 28.7 GB, UD-Q4_K_M
  35.2 GB); the fit and the pick count only what the card holds, and the pick line names the
  system RAM the table takes. The page picks the largest quantization that fits at the context
  and streams you ask for. On a 16 GB card that is UD-IQ2_S (about 78K of context by 0.1.0-beta.3's
  plan on an RTX 4070 Ti SUPER); UD-IQ2_XXS, the quant measured there, gave 185K at a real start.
  Type a longer context and the pick moves down. Its speed-up is the model's
  own MTP block: nothing more to download.
- **Downloads:** progress of every download and conversion, the download folder and the free
  space there; with nothing running, the models downloaded last.
- **Start:** a model with the measured speculation and its precision (exact output or the
  faster default), then a chat window on it, or its OpenAI-compatible address for other apps
  (`http://127.0.0.1:PORT/v1`, the port on the model's line in its GPU card).
- **Activations** (under the pick, with the KV cache): the precision of the inputs the matrix
  multiplies take. **Auto** (recommended) is the engine's choice; **16-bit** (`--activations
  exact`) is the closest to the original model and reads prompts slowest; **mixed (fast)**, the
  usual default, takes 8 bits on wide calls (prompt reading, speculative checks) and 16 when
  generating; **8-bit everywhere** is the fastest, slightly less accurate, for Qwen models only.
  The KV cache's values say the same under the buttons: BF16 exact but the most memory, INT8 and
  FP8 half the memory (about twice the context) with answers almost unchanged, NVFP4 a quarter
  (long texts lose some accuracy), K8V4 about 40 % of BF16.
- **Log:** the **Log** button on a model's line in its GPU card shows its start and serving log
  (the last 2,000 lines, kept in memory: there is no log file, on Linux or Windows, and it is gone
  when `ninferno-ui` exits). For a log file, start the model with `ninferno-serve` yourself and
  redirect its output.
- **Other machines:** a model the page starts listens on 127.0.0.1 only. To use it from your
  network, run the page with `--listen 0.0.0.0` (it then requires its access key, see Options) and
  call `http://HOST:8090/chat/ID/v1/chat/completions` (and `/v1/models`) with
  `Authorization: Bearer KEY`, the page's key. A page listening beyond loopback starts its models
  with `--remote-media off`: they take images and documents inline only, never by URL. Set
  `NINFERNO_API_KEY` for `ninferno-ui` as well to make the models themselves ask for a key. Only chat completions and the model list pass through
  the page. For the whole API on the LAN, start the model yourself:
  `ninferno-serve ... --max-concurrency N --host 0.0.0.0 --api-key-file FILE` (`--max-concurrency`
  is 1 unless set: without it, users wait in turn).
- **Calibrate speed-up…** (My models): measures how much the drafter speeds the converted model
  up on the chosen GPU (`ninferno-serve spec-tune`, a 120 s measurement plus the model's loads:
  about 2-4 minutes; a Gemma 4 model needs `ninferno-gemma4` from a source build, and the page
  says so without it). A dialog says what it does, how long it takes and that the GPU is busy
  meanwhile; nothing starts without a yes. The model's row then shows the step, the elapsed time
  against the estimate, and **Stop** (the job ends; the calibration before it stays, as the new
  one is written only at its end). It ends with the result ("speed-up ×1.70 → ×1.92, saved; used
  by the next start") or the error. The result is `<model>.ninferno.spec_profile.json` beside the
  model, and the page's next start of it names it (`POST /api/launch` with `"use_tune": true`)
  where it serves on that GPU; one made for another artifact, GPU class or drafters is left out
  and the start's log says why. A start through the API uses it only when it asks
  (`"spec_profile": true`, which refuses the start where it does not serve, or `"use_tune"`).
- **Polling:** the page asks for the GPUs' and the jobs' state every second while a job runs (a
  start, a download, a calibration), every 5 seconds otherwise, and not at all in a hidden tab.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--version` | | Print the version and exit. |
| `--listen ADDR` | `127.0.0.1` | Address to bind. On another address, other machines need the access key: the log prints `http://ADDR:PORT/?key=KEY`, which opens the page and keeps the key in a cookie (`ninferno_ui_key_PORT`: UIs on other ports keep their own); scripts send `Authorization: Bearer KEY`. Plain HTTP: use a trusted network, or put TLS in front; a proxy on this machine must send `X-Forwarded-For` (else its requests count as local), and the cookie reaches other services on the same host name (marked `Secure` when the proxy sends `X-Forwarded-Proto: https`). |
| `--port N` | `8090` | Port. |
| `--access-key-file F` | `$NINFERNO_UI_KEY`, else made once into `<hub cache>/ninferno-ui/access-key` | The access key: F's first line, 16–256 characters of `A-Z a-z 0-9 . _ ~ -`. |
| `--no-browser` | off | Do not open the page in a browser; only print its address. |
| `--serve PATH` | beside `ninferno-ui` | The `ninferno-serve` binary to start. |
| `--hub-cache DIR` | `$HF_HUB_CACHE`, `$HF_HOME/hub`, `$XDG_CACHE_HOME/huggingface/hub`, `~/.cache/huggingface/hub` | Where downloads go. |
| `--models-dir DIR` | none | Also list the `.ninferno` models in DIR (two levels deep); repeatable. |
| `--offline` | off | No Hugging Face listings; sizes come from estimates. |
| `--keep-originals` | off | Keep a model's download after it was converted (by default it is removed once the converted model loaded; nothing reads it again). |
| `--catalog-url URL` | `$NINFERNO_CATALOG_URL`, else built in | The recommended models from a `catalog.json` at URL, read at start and every 6 hours. |
| `--chat-ui DIR` | the bundled one | The chat window's files (llama.cpp's llama-ui). |

Behind a TLS proxy, give the UI a key (`NINFERNO_UI_KEY` or `--access-key-file F`): without one
it refuses every proxied request, since its default 127.0.0.1 listener makes no key of its own.
The proxy must forward the browser's `Host` header (the page refuses a
change whose `Origin` names another host than `Host`; `X-Forwarded-Host` is not trusted, since
any client can send it), and send `X-Forwarded-For` and `X-Forwarded-Proto`. nginx:

```nginx
location / {
    proxy_pass http://127.0.0.1:8090;
    proxy_set_header Host $http_host;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
}
```

Caddy's `reverse_proxy` keeps `Host` and sends both headers by default
(`ui.example.com { reverse_proxy 127.0.0.1:8090 }`; spelled out: `header_up Host {hostport}`).
With `--listen 0.0.0.0` (or `::`) the log prints the URL with this machine's host name; where
that name does not resolve, use the machine's address.

The models the page starts inherit its environment: `NINFERNO_API_KEY` set for `ninferno-ui`
makes them ask for that key, and the page's proxy to them sends it. The page checks the release
manifest at start, at most once a day (`NINFERNO_UPDATE_CHECK=0` turns it off,
`NINFERNO_UPDATE_URL` names another manifest); an installer's updater is found as
`NINFERNO_UPDATER` or `ninferno-update` beside the binary.

The page talks only to its own server: requests must name its host and, for changes, come from
its own origin as JSON, so another web page in your browser cannot drive it.
