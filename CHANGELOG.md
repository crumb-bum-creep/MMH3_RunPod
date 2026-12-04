# Changelog

## 2.8.0

- **TriPRISM TurboFusion** (Singularity v2 x 10Eros Max, INT8, turbo baked in) is a default checkpoint.
  It downloads first alongside PRISM and everything R2V needs (VAEs, text encoder, preview decoder).
- **Checkpoint recipes.** PRISM gets its own recipe (no turbo, 8 steps, Euler, beta, shift 12/3) and
  TriPRISM its own (no turbo, 8 steps, Euler, beta57, shift 12/6), neither with extra passes. Picking the
  checkpoint picks its recipe in every mode, in Create and in Batches; the A/V switch to Legacy leaves it
  alone.
- **beta57 and bong_tangent schedulers** (RES4LYF, pinned, installed without its requirements plus
  PyWavelets) in every scheduler dropdown and the Batch Planner. The image build fails if RES4LYF doesn't
  load or beta57 isn't registered. Restart ComfyUI, and reconnecting to it, refresh Studio's cached
  sampler and scheduler lists. Built-in defaults are unchanged.
- **Drag and drop, paste.** Drop files anywhere, or paste an image, instead of opening the file picker:
  into an open picker, Create's references or frames, References, or (zips) Batches.
- Fixed: the LoRA picker said a LoRA was "already added" when it wasn't (2.7.0).
- Fixed: a job on PRISM waited for the stock model of its mode to finish downloading.
- **Removed:** the Eros two-pass ComfyUI workflows, their node packs and models, the Eros beta5 model, the
  latent upscalers, and the System list's optional installs. Files already on a volume stay; Studio stops
  managing them. Also removed: unused node packs from the image and dead code.

## 2.7.0

- **Batches.** Plan prompts on your computer with `scripts/batch_planner.py` (the Batch Planner, now in
  the repo; `scripts/prompt_lab_sync.py` keeps its embedded prompts, recipes and turbo LoRAs in step) and
  export a `.mmh3batch.zip`. **More → Batches** imports it (upload, or drop it into
  `/workspace/mmh3/batches/inbox/`), shows every prompt with its mode, length, aspect, recipe and first
  frame, and queues the ticked ones in order through the same path as Create. You pick base model,
  megapixels and LoRAs (prefilled from Create, then from the batch's last run), and optionally one aspect
  or one recipe per mode; length always stays the batch's. Auto prompts are drafted by the pod as usual.
  Custom recipes travel with their jobs (Retry and Reuse keep them). A LoRA with no file for a mode is
  skipped for that mode with a note. Each clip's record names its batch, and Queue rows show it. A zip
  with unsafe paths, a wrong format or version, missing or damaged files, or over 4 GB is refused whole;
  a prompt that can't queue is shown unticked with the reason. Re-importing updates the batch in place.
- **Continue, with motion, and loops.** Continue (Library, or an uploaded clip in References) offers
  *From its last frame* (Image mode, as before) or *Carry on the motion*: Reference mode with the clip's
  last N seconds as `<Video 1>` (sound optional) and its last frame as `<Picture 1>`. *Loop back to the
  start* adds its first frame as the end anchor, so the new clip leads straight back into the original.
- **PRISM is the first model a new pod downloads**: Singularity v2 x 10Eros Max PRISM (INT8), from Hugging
  Face, the same file as its CivitAI page. It's in the base-model picker for Text, Image and Reference.
- **Eros beta5 is no longer offered** (no Download button, no `MMH3_DOWNLOAD_EROS`). A volume that already
  has it still lists it.
- **The image-editing workflows and their image VAE are dropped.** Copies already installed in ComfyUI
  stay; Studio stops managing them.
- **The CivitAI browser stays open.** Opening a version (to install it, or just to look) and coming back
  returns to the same results, search and toggles, and so does reopening the browser.
- Fixed: CI's workflow check counted rgthree's editor-only nodes as missing, which blocked the 2.6.x image
  builds. They're now treated like ComfyUI's own notes and reroutes.
- The Eros two-pass workflows and their model are pinned to the LokkenJP repo commit they were checked
  against (`revision:` in models.yaml): the author has since moved those files under `Older_ErosMax/`.

## 2.6.2

- **Removing a base model while it downloads stops the download.** It used to carry on in the background,
  writing into the deleted file (using disk you couldn't see) and holding up every checkpoint queued
  behind it until the whole file had streamed. The next one now starts straight away. Removing or
  uninstalling a LoRA stops its download too.
- **Cancel** on a downloading or queued base model. What has arrived is kept, and Resume carries on from it.

## 2.6.1

- **The "Switching fl2v → ref2v" note says what it's doing and why.** It now reads like *Unloading the
  T2V/I2V models (loaded by your Image clip 4 min ago) to load R2V*, or *Switching base model: stock →
  eros*, and each switch is written to studio.log with the job. Studio only unloads when the last job it
  ran used the other family or another base model; R2V after R2V never unloads (an end-to-end test
  checks this), so the note now names the job that caused it.
- A job that was mid-switch when Studio restarted no longer keeps showing that stale note while queued.

## 2.6.0

- **ComfyUI 0.45** (base image `cu130-comfy0.45.0-989d93d0`, same CUDA 13 / torch 2.11). It loads
  W6A8 checkpoints and checkpoints with PDD heads baked in (Eros beta7 fix1), and has the native H3
  latent upscaler. Studio's own nodes have the same inputs as on 0.36; CI validates every Studio graph
  against 0.45 before an image is built.
- **LokkenJP's Eros two-pass workflows in ComfyUI** (Workflows → *Studio extras*): *Eros beta7 two-pass
  (simple)* and *(advanced, RefMods)*, from LokkenJP/TenEros_Max_optimized_learned. Their node packs are in
  the image, pinned: rgthree, MiniMaxH3Mod, the H3 latent upscaler, H3 PowerLoraStack, Lokken VideoTools and
  NVIDIA VFX (RTX super resolution / frame generation). Their models are a new optional group, `lokken`
  (Eros beta7 fix1 activation-learned HQ, 18.7 GB, and the 2D/3D latent upscalers): System → ComfyUI
  workflows → **Get models** downloads them and keeps them on later boots. File names are fitted to the pod
  on install: the preview decoder `taeh3_2d_kijai.safetensors` is the pod's `taeh3.safetensors` under
  another name (same SHA-256), and the workflows use the pod's text encoder and video VAE instead of
  downloading 18 GB of alternates. CI checks that every node in both workflows registers.
- Workflows in `config/workflows.yaml` can come from a plain `url:` (no CivitAI token needed).

## 2.5.1

- **A downloaded checkpoint no longer reloads on every prompt.** After each job, Studio asked ComfyUI
  to drop its cached outputs once RAM passed 70%. ComfyUI does that by resetting its whole node cache,
  and that cache is what holds the loaded diffusion model, so the next job loaded the checkpoint from
  disk again. The stock INT8 model mostly stayed under the line; a 20–40 GB downloaded checkpoint plus
  the text encoder sits above it on its own, so every prompt paid a full reload. The trim is now skipped
  when the next queued job uses the same models, or when nothing is queued. The idle safety net (85%)
  now waits for 10 minutes without a job (`memory.idle_unload_after_seconds`) instead of unloading
  right after the clip finishes.

## 2.5.0

- **Checkpoints picked in the CivitAI browser now actually download.** They were listed as base models
  and then never arrived. The download ran inside Studio as one plain stream with no retry: a single
  dropped connection anywhere in a 20–60 GB transfer deleted what had arrived and recorded a failure
  that nothing on screen showed, and a Studio restart (or a pod restart) lost the queue, with nothing
  re-queueing checkpoints at boot. Boot-time models never had the problem because they go through the
  Hugging Face downloader, which retries and resumes. Now every CivitAI download resumes from its
  `.part` file and retries with a fresh link (8 attempts); a refusal, a web page instead of a file, or a
  full disk fails at once with the reason. Checkpoints download on their own lane, so they never wait
  behind LoRAs (or the reverse), and an unfinished one is picked up again at boot. Base models show
  *Downloading 34% · 7.1 of 21 GB*, the reason a download stopped, and Retry / Resume. A second tap
  never queues the same file twice.
- **Restarting a pod that RunPod migrates no longer downloads everything twice.** A migrated pod can
  start while RunPod is still copying the old `/workspace` in, so the provisioner saw an empty volume
  and started fetching ~100 GB while the copy landed on top. Before any download (models, LoRAs,
  checkpoints, workflows) Studio now checks the volume: core models already there means a normal
  restart; otherwise it watches for files arriving that nobody in the container is writing (90 s on an
  empty volume, 5 min when Studio's own files are there but the models aren't). While a copy is
  running every download waits, and Create/System say so with a *Download now* button. A model file
  that is still growing on its own is never downloaded next to itself. This is a heuristic (RunPod
  doesn't flag a migration), so it errs toward a short wait.
- **No more recommended LoRAs under Quick install.** A new volume starts with an empty catalog. An
  existing one drops the old recommended entries once, unless you installed one or set it to download
  on startup.
- **Add by link or id** (LoRAs & models): CivitAI model pages, download links (`fileId` respected),
  version ids (`m:` for a model id), AIR URNs, Hugging Face file links, repo links or `owner/repo`
  (pick files from the repo), and direct `.safetensors` links. *Check first* shows what was found (name,
  version and the model's other versions, base model with a warning if it isn't H3, each file's size and
  mode) before downloading; turn it off to install the suggested file right away. LoRA or base model is
  taken from CivitAI, or guessed from the name and size elsewhere, and can be overridden. `HF_TOKEN` is
  used for gated Hugging Face repos.
- **Subjects (beta).** Characters, settings and objects with descriptions, role-tagged references and
  variants (add to / replace the description, keep or drop the base references, no voice). In Create →
  Reference they fill `<Subject N>` slots: references come with them and Studio writes their
  `subject_definitions` lines. Auto keeps each subject's appearance in that line only, so a subject can be
  swapped in a finished prompt without regenerating it: the line and tags are rewritten in place, other
  tags renumbered, an Auto idea's names follow ("Bob" becomes "Steve"), leftovers of the old subject are
  listed, and *Tidy with AI* fixes only those (Undo puts it back). *Insert subject lines* does the same for
  a prompt you wrote. Off unless you add a subject; references and kits are unchanged.

## 2.4.1

- **Replace a reference in place.** Tap a reference in Create (or its ↻) to swap it for another
  file of the same kind. It keeps its slot and tag, so `<Picture 1>` stays `<Picture 1>` and the
  others don't move. A replaced clip keeps your sound on/off choice.
- **Prompt Lab** (`scripts/prompt_lab.py`): a one-file local page for drafting, tweaking and saving
  prompts with OpenRouter, no GPU. Its references can be replaced in place too (tap, or drop a file
  on the tile).

## 2.4.0

- **CivitAI search finds what you type.** CivitAI's own search only matches the start of a model's
  name, so "eros" found nothing and "H3 Eros" found anything named "H3 …". With *MiniMax H3 only*
  on (the default), Studio now loads the whole H3 listing (about 800 LoRAs and 30 checkpoints, a few
  seconds, cached for 15 minutes) and searches it itself: every word you type, anywhere in the name
  ("cherry" finds PinkCherry), then creator, tags, version names, trigger words and file names.
  Bookmarks are searched the same way. Every-base-model search is still CivitAI's.
- **Checkpoint versions no longer show 0 files.** CivitAI now labels checkpoint weights "Diffusion
  Model" (and some "UNet"), which Studio skipped. GGUF-only versions now say *GGUF only* and explain
  that this pod can't load them, instead of looking empty.
- Mode detection reads CivitAI's camelCase file names ("comfyRef2vaPruned" is R2V), and falls back
  to the version name when no file name says.
- **Animated live preview.** While a clip samples, the Queue shows a ~7 fps loop of the whole clip
  instead of its first frame, decoded by the same tiny preview VAE. The loop keeps playing between
  polls and each step's preview replaces the last only once it has loaded. Settings → Animated live
  preview turns it off.
- `scripts/export_favorites.py`: zips your starred clips with their prompts, settings and reference
  files. Upload it to `/workspace` in Jupyter and run it there.

## 2.3.0

- **Image editing in ComfyUI.** The *MiniMax H3 Image Editing* workflows by their CivitAI author
  (v1 simple, v2 with up to nine references) are installed into ComfyUI's Workflows sidebar under
  *Studio extras*. They're downloaded on the pod with `CIVITAI_TOKEN` (CivitAI requires a login for
  them), never bundled, and never overwritten once present, so your edits survive restarts.
- On install they're fitted to this pod: the official H3 file names they ask for (nvfp4 text
  encoder, other UNET/VAE variants) point at the files here; v2's empty rgthree LoRA loader is
  removed and the model wired straight to the sampler; v1's optional before/after compare
  (ComfyUI-RMBG) is muted. The edit itself is saved as usual. Both open with no red nodes.
- The experimental single-image H3 VAE v2 needs (`Mamad8/MiniMax-H3-Image-VAE`, 5.2 GB, images only)
  downloads with the core models into `models/vae/`. Video generation never uses it.
- System → ComfyUI workflows shows each workflow's state, and any node or model file it names that
  this ComfyUI doesn't have. *Get* downloads it now, *Reset* restores the original.

## 2.2.2

- **The Queue's "now rendering" card no longer freezes.** If a job finished in the moment the runner
  was double-checking ComfyUI's history, both paths tried to record the result. The second one
  raised, the job was stranded as "running", and the queue carried on without it: the card kept
  showing that job's prompt, timer and last preview, and new previews were filed under it. The
  fallback now only records a result once. Anything unexpected while running a job now fails that
  job with the reason instead of stranding it, and live previews go to the newest running job.
  A job stranded before this update is collected from ComfyUI's history when Studio restarts.

## 2.2.1

- **Deleted clips no longer come back.** VideoHelperSuite numbers each new clip after the highest
  one in the folder, so deleting the newest clips handed their exact names to the next renders, and
  phones then showed the cached deleted clip at that address. Deleting the newest clip now leaves
  one small `<MODE>_<n>-number-reserved.txt` per prefix so numbers keep going up, and thumbnail
  and video URLs carry the file's timestamp so a cached copy can never stand in for a new file.

## 2.2.0

- **Legacy · Euler (R2V)**: Ref2V turbo v0.1 at 0.85, 4 steps, Euler + Beta 0.6/0.6, extra low-noise
  passes 2 steps 0.8 → 0 linear, model-default shift. The v0.1 LoRA downloads with the core models
  again. Create switches to this recipe when a video or audio reference is added and back when the
  last one is removed. Picking another recipe by hand sticks.
- **More → Recipes**: make your own recipes (any turbo LoRA for the mode, or none; steps, sampler,
  scheduler, shift, extra passes, reference size), duplicate the built-ins, choose what Create
  shows, what Compare renders (any two or more), the default, and the R2V video/audio recipe.
  *Save as recipe* in the Tune drawer turns your tuning into one.
- **Full settings**: every value a clip is sampled with (base model and file, turbo LoRA and file,
  strength, steps, sampler, scheduler and its parameters, shift, extra passes, reference size,
  output size), from Create before you queue, on queued jobs, and on every clip in the Library.
- A family only waits for the turbo LoRA its recipe uses, so a LoRA still downloading never holds
  up the other recipes.
- Removed the "original" reference size from Tune. ComfyUI's R2V node only accepts max or match,
  so jobs with it failed; a saved "original" now runs as max.

## 2.1.0

**Prompts, rewritten from MiniMax's official guides** (`VIDEO_PROMPT_WRITING_GUIDE_base_en.md` and
`_ref_en.md` on huggingface.co/MiniMaxAI/MiniMax-H3)
- Text, Image and Reference system prompts follow the guides: `<d>[English] …</d>` dialogue with
  stable `(S1)` speaker IDs, voiceover / `<scenetrans>` / `<cutoff>`, the camera vocabulary with
  amplitude and speed, MM:SS.mmm cuts, and the six-section full-reference format for R2V.
  Your house style (smartphone look by default, ARRI/Panavision for film scenes, lived-in locations,
  micro-expressions, explicit language) is kept as a section the user's idea overrides.
- Image mode picks the guide's task from the frames you give it: start only (I2VA), start + end
  (FL2VA), or **end only (L2VA, new)**. Each has its own prompt. Studio writes the first-line
  alignment instruction itself, so its shot number and seconds always match the final prompt and
  the clip's real length, including after you change the length or edit the prompt.
- Prompt edits you saved for the old defaults no longer override the new ones. They're kept, and
  More → Auto prompt instructions offers "Load my old version".

**New**
- **Tweak**: under any prompt (typed, or an Auto draft) and on a queued job, ask for a change in
  plain words ("make it night", "she whispers instead") or tap a quick one (More detail, Tighter,
  Add dialogue, …). The prompting model edits only what you asked for and keeps the format, tags
  and timing intact. Undo restores the previous version.
- **Library**: a NEW pill and amber ring on clips you haven't opened, a count on the Library tab,
  a New filter and Mark all watched. Thumbnails show the file name (`T2V_00042`). The player has
  previous/next buttons, swipe on the video and ← → keys, and favourite/delete update in place.
  Copy prompt button.
- **LoRAs**: the seed catalog no longer downloads on boot. All of it is under **Quick install**
  (one tap to Get, live progress) in the LoRA screen and in Create's LoRA picker. Per-LoRA "Download on startup" switch, and Uninstall (deletes the files,
  keeps it under Quick install). An existing volume picks up the split once.

**Fixed**
- Typing in the LoRA search no longer re-renders the screen and drops the keyboard.
- The Library refreshes on its own when a clip finishes.
- Prompt-writer replies get a larger token budget, so long R2V prompts and reasoning don't truncate.

## 2.0.0: MMH3 Studio (rewrite)

A clean rewrite on the `studio` branch. `main` is untouched, so the old image stays available.

**Why the rewrite.** The previous app had grown in layers. `server_v2.py` was copied over
`server.py` at container start. Overlay scripts were injected into the HTML with string replace.
Generation profiles added and removed graph nodes at queue time. About 50 tests asserted source
text, so any restructuring "failed". Real fixes lived on branches that were never merged.
Reverting any one change meant untangling all of it.

**Fixed**
- **RAM creep and OOM.** Root cause: ComfyUI 0.32 sized its cache against host RAM, not the
  container limit (fixed upstream in 0.34). The image moves to the v9 base (ComfyUI 3dd559d,
  0.36 line) and adds family-switch unloads, an explicit cache headroom, and dynamic VRAM kept off.
- **R2V camera drift.** The 4-step v0.1 Ref2V LoRA with `seeds_2` is gone; R2V uses the released
  8-step v1.0 768p LoRA.
- **OpenRouter key exposure.** The key no longer goes into ComfyUI workflows, where it was visible
  in `/history` to anyone with the pod URL.
- **Multi-file LoRA versions.** An R2V file shipped as a secondary file, or a motion helper, was
  never downloaded before. Now every file is downloaded and used per mode.
- **Jobs that "completed" with no video** are now reported as failures with ComfyUI's actual error.

**New**
- A queue owned by Studio: mixed families, pause, reorder, per-job prompt editing, run again, and
  recovery if Studio restarts mid-render.
- Auto prompts drafted in Studio: preview and edit them, and they are written in the background
  for queued jobs.
- Recipes as data, with a per-job tuning drawer, and Compare with synced side-by-side playback.
- Live sampler preview, step and ETA, and a tally in the top bar.
- Reference kits, phone uploads, and automatic soundtrack detection so `<Audio N>` tags stay
  correct.
- Continue from last frame, and any output as an R2V reference.
- CivitAI browser (search, bookmarks, collections), including checkpoints into the base-model
  picker.
- Optional Studio password (`MMH3_PASSWORD`).
- Font bundled; the UI has no outside dependencies.

**Kept, same on-disk formats**: models layout, outputs, `output_library.json` (favorites and
groups), `output_meta.json` and `.h3.json` records, `assets.json` nicknames, `loras.yaml`,
`system_prompts.yaml`.

**Removed**: rgthree Power Lora Loader (plain `LoraLoaderModelOnly` chain), the OpenRouter nodes
(prompting happens in Studio), the staged/cache-first memory guard, and hardware profiles.
