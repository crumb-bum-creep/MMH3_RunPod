# MMH3 Studio

MiniMax H3 video (picture and soundtrack in one pass) on a RunPod GPU, driven from your phone.

Studio is a ComfyUI runtime plus a phone-first app on port 7860 that queues jobs, drafts prompts,
manages references and LoRAs, and keeps a library of everything you make. ComfyUI's own editor
stays available on 8188.

## Deploy on RunPod

1. **Image.** `ghcr.io/crumb-bum-creep/mmh3-runpod:studio`. CI builds it from this branch after
   the tests pass. `:studio-<sha>` pins an exact build.
2. **Volume.** Attach your network volume at `/workspace`. An existing MMH3 volume works as-is:
   models, outputs, favorites/groups, LoRA catalog, nicknames and system prompts all carry over,
   and nothing is re-downloaded. A new volume needs about 100 GB.
3. **Ports (HTTP).** `7860` Studio, `8188` ComfyUI, `8888` JupyterLab.
4. **Environment variables.** Use RunPod secrets for the keys.

   | Variable | Purpose |
   |---|---|
   | `OPENROUTER_API_KEY` | Auto prompts. You can also paste a key in System instead. |
   | `CIVITAI_TOKEN` | LoRA and checkpoint downloads, CivitAI bookmarks and collections |
   | `HF_TOKEN` | Optional. Faster, rate-limit-free model downloads |
   | `MMH3_PASSWORD` | Optional. Puts a login on Studio. Recommended, since pod URLs are public. |
   | `JUPYTER_TOKEN` | Optional. Puts a login on JupyterLab. |
   | `COMFY_EXTRA_ARGS` | Optional. Extra ComfyUI flags, appended last. |

5. **First boot.** Open port 7860. Studio is up within seconds and shows download progress. You
   can queue jobs right away; they start once their models are on disk. The two PRISM checkpoints
   (**PRISM** and **TriPRISM TurboFusion**, both Singularity v2 x 10Eros Max) and the shared VAEs and
   text encoder download first. Both work in every mode, so you can render on them before the stock
   models finish.
6. **Restarting a stopped pod that RunPod migrates.** The new pod can start before RunPod has finished
   copying your old `/workspace` over. Studio checks for that before downloading anything: if the
   models aren't on the volume yet, it watches for a short while, and while files keep arriving it
   holds every download (Create and System say so) until the copy has been quiet for 3 minutes. Then
   it fetches only what the copy didn't bring. *Download now* skips the wait. Settings live under
   `provisioning.migration_guard` in `settings.yaml`; `MMH3_MIGRATION_GUARD=0` turns it off.

## Using it

- **Create.** Pick Text, Image or Reference, and either write the full prompt or switch to
  **Auto** and write an idea. *Preview the prompt* drafts it so you can read and edit it before
  queueing. You can also skip the preview: Auto jobs get their prompt written in the background
  while earlier jobs render. Image mode takes a start frame, an end frame, or both.
- **Tweak.** Under any prompt, ask for a change in plain words ("make it night") and the prompting
  model edits just that. Undo puts the previous version back. Also on queued jobs.
- **Prompts.** Auto and Tweak follow MiniMax's own prompt-writing guides (T2VA, I2VA, FL2VA, L2VA
  and full-reference). They're editable in More → Auto prompt instructions.
- **Speed.** Picks a recipe (below). **Compare** queues the same prompt and seed once per recipe;
  Library → Comparisons plays them side by side, in sync.
- **Queue.** Shows the live sampler preview, the current step and a real ETA. You can pause,
  reorder, cancel, edit a waiting job's prompt, or run a finished job again. The red tally in the
  top bar follows the render from any screen.
- **Library.** A contact sheet of every output, including those from the old build, with file
  names on the thumbnails and a NEW pill on clips you haven't opened yet. Open a clip to step
  through the rest (‹ ›, swipe or arrow keys), favorite it, group it, **Reuse** its exact settings,
  **Continue** (see below), use it **as a reference**, download it
  or delete it.
- **Drag and drop, paste.** Drop files anywhere (or paste an image or screenshot) instead of using the
  file picker: Create adds them as references or frames (drop on the end slot to set the end frame),
  an open picker uploads them, References uploads them, and Batches imports dropped zips.
- **References.** Upload images, clips and audio from your phone and save named **kits** of
  references to reuse in R2V. Tags like `<Picture 1>` are shown on each tile, and a clip's
  soundtrack can be toggled.
- **Subjects (beta).** In References → Subjects, define a character, setting or object once: a
  description plus pictures, clips or a voice, each with a role (face, outfit, voice). Add variants
  (an outfit, a simpler look, no voice). In Create → Reference, *+ Subject* fills `<Subject 1>`,
  `<Subject 2>`…: its references are added for you and its `subject_definitions` line is written by
  Studio. Auto is told to keep each subject's look in that one line, so you can **swap** a subject
  (or a variant) in a finished prompt: its line and reference tags are rewritten in place, other tags
  are renumbered if they move, and anything of the old subject still mentioned is listed, with
  *Tidy with AI* to fix just that. Plain references and kits work exactly as before.
- **More → LoRAs and models.** Your catalog, plus **Browse CivitAI** (search, bookmarks and your
  collections), with LoRAs and base checkpoints filtered to MiniMax H3, and **Add by link or id**:
  a CivitAI model page, download link, version id or AIR, a Hugging Face file or repo link (or
  `owner/repo`), or any direct `.safetensors` link. With *Check first* on, Studio shows the model and
  every file it found (size, mode, base model) before downloading; off, it installs the suggested
  file straight away. Downloads resume after a dropped connection or a restart, and base models
  show their progress (Retry / Resume when needed). LoRAs set not to download on startup sit under
  **Quick install**, one tap away (`auto_install` in `loras.yaml`). No LoRAs are pre-listed.

- **Continue a clip** (Library, or any uploaded video in References). *From its last frame* starts an
  Image-mode clip on that frame. *Carry on the motion* sets up Reference mode with the clip's last few
  seconds (you pick how many) as `<Video 1>` and its last frame as `<Picture 1>`, so movement, camera,
  light and sound carry over. *Loop back to the start* also adds its first frame as `<Picture 2>`, where
  the new clip has to end, so the two play back to back as a seamless loop.
- **More → Batches.** Import batches planned on your computer (below), pick the base model, quality and
  LoRAs, and queue them all at once.

## Prompt Lab: workshop prompts without a GPU

`scripts/prompt_lab.py` is one file that runs on your own computer with plain Python 3.9+
(nothing to install). `python prompt_lab.py` opens a page in your browser where you pick
Text / Image / Reference, add frames or references, set the length, draft a prompt from an
idea, edit it, Tweak it, and save the ones you like. It sends OpenRouter the same request
Studio sends on the pod: the same system prompts, frame and duration block, keyframe
alignment line and reference tags. Saved prompts are in `prompt_lab_data/saved.json` next
to the script; Copy one into Create when your pod is up. The system prompts are embedded;
after changing `config/system_prompts.yaml`, run `python scripts/prompt_lab_sync.py`.

## Batch Planner: plan whole batches without a GPU

`scripts/batch_planner.py` is a one-file local app like Prompt Lab (`python scripts/batch_planner.py`,
plain Python 3.9+). It keeps **batches**: lists of prompts with their frames and references, each with
its mode, aspect, length and recipe, written now (Draft and Tweak ask OpenRouter the way Studio does) or
left as an idea for the pod to draft. Export a batch as one `.mmh3batch.zip`, then in Studio open
**More → Batches → Import** (or drop the zip into `/workspace/mmh3/batches/inbox/` and tap it there).
Base model, megapixels and LoRAs are picked on the pod (starting from Create's current choices), and
you can set one aspect or one recipe per mode for everything. **Length is fixed by the batch.**
Re-importing an edited export updates the batch in place. Its files land in References.
`python scripts/prompt_lab_sync.py` re-embeds the system prompts, recipes and turbo LoRAs into both tools.

## Recipes (`config/recipes.yaml`)

A recipe is only values: turbo LoRA, strength, steps, sampler, scheduler, and optionally sigma
shift and extra low-noise passes. The graph never gets rewired.

| Family | Recipe | What it is |
|---|---|---|
| T2V / I2V | **Balanced** (default) | FL2V turbo 8-step v1.0 768p, strength 1.0, shift 6/3. This is your previous known-good setting, and LightX2V's trained shift for 768p. |
| | Fast | FL2V turbo 4-step v1.2 768p, shift 6/3. About half the sampling time. |
| | Upstream v9 | Hearmeman v9: strength 0.8, ComfyUI's default shift 12/3, plus extra passes (slower). |
| R2V | **Balanced** (default) | Ref2V turbo 8-step v1.0 768p, strength 1.0, shift 12/3. Your previous known-good setting. |
| | Balanced · shift 6 | Same at 6/3, like every other 768p turbo LoRA. Unpublished for Ref2V, so run a Compare. |
| | Upstream v9 | Strength 0.85, default shift, extra passes. |
| | Legacy · Euler | Ref2V turbo v0.1 at 0.85, 4 steps, Euler + Beta (0.6/0.6), extra passes 0.8 → 0, default shift. The low-drift baseline from the old build. Create switches to it automatically when you add a video or audio reference, and back when you remove it. |

**Checkpoint recipes.** Picking a checkpoint that has its own recipe selects it in every mode (and
picking another checkpoint puts the default back). Both have no turbo LoRA (it's baked in), 8 steps,
Euler and no extra passes:

| Checkpoint | Recipe | Scheduler | Shift |
|---|---|---|---|
| PRISM | **PRISM** | beta | 12/3 |
| TriPRISM TurboFusion | **TriPRISM** | beta57 | 12/6 |

**Schedulers.** RES4LYF adds **beta57** (beta with alpha 0.5, beta 0.7) and **bong_tangent** to every
scheduler dropdown. They are options only: no built-in recipe besides TriPRISM uses them. *Restart
ComfyUI* refreshes the lists.

Every setting can be tuned per job under *Tune this recipe*, and *Full settings* shows exactly
what will be sent to ComfyUI. Every output records the resolved recipe (Library → open a clip →
Settings used).

**More → Recipes** is where you make your own (from scratch, by duplicating one, or with *Save as
recipe* from the Tune drawer), choose which recipes Create offers, which ones Compare renders,
the default, and which recipe R2V switches to for video/audio references. Your recipes and
choices live in `/workspace/mmh3/config/recipes.yaml`, on top of the image's.

## Memory: why RAM stays flat now

The previous image ran ComfyUI 0.32, which sized its RAM cache and pinned memory against the
*host's* RAM rather than the container's limit, so it kept caching until the pod was OOM-killed.
ComfyUI fixed this in 0.34 (Comfy-Org/ComfyUI#15927), and this image is on the 0.36 line. On top
of that fix, Studio:

- **Unloads models when the family changes.** It feeds ComfyUI one job at a time; when the next
  job needs a different model family (T2V/I2V ↔ R2V) or base checkpoint, it fully unloads first.
  You can queue any mix without babysitting.
- **Sets the cache headroom explicitly.** ComfyUI starts with `--cache-ram` at 12% of the
  container limit (12–32 GB).
- **Keeps dynamic VRAM off** (`--disable-dynamic-vram`), which MiniMax INT8 needs
  (Comfy-Org/ComfyUI#15271).
- **Drops cached outputs after a job** when RAM passes 70%, unless the next job (or your next prompt)
  uses the same models: ComfyUI's cache reset would drop the loaded model too. The idle safety net
  (85%) only unloads after 10 minutes without a job.

System shows the container-limit numbers, which are the ones the OOM killer uses.

## LoRAs with several files

A CivitAI version can ship several files, for example `X.safetensors` for T2V/I2V plus
`X-ref2va.safetensors` for R2V, or a visual LoRA with a motion helper. The catalog
(`/workspace/mmh3/config/loras.yaml`, same format as before plus a `files:` list) records each
file's mode family (`fl2v`, `ref2v`, `any`) and role (`main`, `helper`). At generation time
Studio loads the right file or files for the mode. Families and roles are guessed from file
names and editable in the LoRA sheet. Existing single-file entries have their extra files
discovered on the first sync.

**Collections.** CivitAI's public API only lists your *bookmarks*. Your named collections come
through the site's own API, which accepts your API key but is undocumented, so treat that tab as
best-effort. When it fails it says why.

## Where things live

```
/workspace/ComfyUI/models        models (unchanged layout)
/workspace/ComfyUI/input/mmh3    uploads, kit files, last frames
/workspace/ComfyUI/output/MMH3   videos (<MODE>_#####-audio.mp4 + .h3.json record + .png first frame)
/workspace/mmh3/config           settings.yaml (your overrides), loras.yaml, system_prompts.yaml, secrets.json
/workspace/mmh3/data             library, kits, jobs, indexes
/workspace/mmh3/logs             comfyui.log, studio.log, provision.log, supervisor.log (also viewable in More → Logs)
```

## Development

```
python scripts/dev_workspace.py /tmp/ws                     # a fake volume that looks like yours
python tests/fake_comfy.py --port 8189 --output /tmp/ws/ComfyUI/output &
MMH3_WORKSPACE=/tmp/ws python -m studio.server              # http://localhost:7860
python -m pytest tests                                      # unit + end-to-end against the fake ComfyUI
python scripts/validate_graphs.py --setup-dummies <ComfyUI dir>   # real ComfyUI prompt validation
```

The code layout is one module per job: `graph.py` builds the ComfyUI prompt, `recipes.py`,
`jobs.py` (the queue), `prompting.py`, `library.py`, `loras.py` (catalog + downloads), `civitai.py`,
`sources.py` (add by link), `subjects.py`, `batches.py`, `provision.py`, `bootgate.py` (migration guard),
`supervisor.py`, `server.py`, and `web/` holds the phone app (no build step).
