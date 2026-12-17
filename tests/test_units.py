"""Recipes, LoRA file selection, CivitAI file classification, library migration."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from studio import civitai, library, loras, media, paths, recipes, util


def test_every_recipe_resolves_and_names_real_models():
    models = util.image_yaml("models.yaml")["models"]
    for fam, spec in recipes.catalog().items():
        assert spec["default"] in spec["recipes"]
        assert set(spec["compare"]) <= set(spec["recipes"])
        mode = "t2v" if fam == "fl2v" else "r2v"
        for rid, r in spec["recipes"].items():
            resolved = recipes.resolve(mode, rid)
            if r["lora"] is None:  # a checkpoint's own recipe (turbo baked in)
                assert rid in {c.get("recipe") for c in util.image_yaml("models.yaml")["checkpoints"].values()}, rid
            else:
                assert r["lora"] in models, rid
                assert fam in models[r["lora"]]["used_by"], f"{rid} uses a LoRA for the other family"
                assert models[r["lora"]].get("role") == "turbo", rid
            assert resolved["steps"] >= 1
        assert spec["av_recipe"] is None or spec["av_recipe"] in spec["recipes"]


def test_known_good_defaults_are_preserved():
    """The defaults are the settings the previous build ran (9d134f3)."""
    fl = recipes.resolve("t2v")
    assert (fl["steps"], fl["strength"], fl["shift"], fl["lora"]) == (8, 1.0, [6.0, 3.0], "fl2v_turbo_8step")
    r2 = recipes.resolve("r2v")
    assert (r2["steps"], r2["strength"], r2["shift"], r2["lora"]) == (8, 1.0, [12.0, 3.0], "ref2v_turbo_8step")
    assert r2["sampler"] == "euler"  # never seeds_2: that recipe drifted the camera


def test_retired_original_ref_size_falls_back_to_max():
    assert recipes.resolve("r2v", "balanced", {"ref_image_size": "original"})["ref_image_size"] == "max"
    assert set(recipes.REF_IMAGE_SIZES) == {"max", "match"}


def test_legacy_euler_is_the_low_drift_baseline():
    """v0.1 @ 0.85, 4 steps, Euler + Beta, extend 2 steps 0.8 -> 0 linear, model-default shift.
    Opt-in (and the audio/video recipe), never the R2V default."""
    r = recipes.resolve("r2v", "legacy_euler")
    assert (r["lora"], r["strength"], r["steps"], r["sampler"], r["scheduler"]) == (
        "ref2v_turbo_4step_v01", 0.85, 4, "euler", "beta")
    assert r["extend"] == {"steps": 2, "start": 0.8, "end": 0.0, "spacing": "linear"} and "shift" not in r
    cat = recipes.catalog()["ref2v"]
    assert cat["default"] == "balanced" and cat["av_recipe"] == "legacy_euler"


def test_your_recipes_and_choices(workspace):
    recipes.USER_FILE.unlink(missing_ok=True)
    try:
        mine = recipes.save_recipe("ref2v", {"label": "Base 20", "lora": "none", "steps": 20, "sampler": "euler",
                                             "scheduler": "simple", "shift": "default", "extend": "off",
                                             "ref_image_size": "match"})
        assert mine["id"] == "my_base_20" and mine["lora"] is None
        r = recipes.resolve("r2v", "my_base_20")
        assert r["steps"] == 20 and r["lora"] is None and "shift" not in r and "extend" not in r
        again = recipes.save_recipe("ref2v", {"label": "Base 20", "steps": 20, "lora": "ref2v_turbo_8step"})
        assert again["id"] == "my_base_20_2"  # a new recipe never overwrites another
        with pytest.raises(recipes.RecipeError):
            recipes.save_recipe("ref2v", {"label": "x", "lora": "fl2v_turbo_8step"})  # other family's LoRA
        with pytest.raises(recipes.RecipeError):
            recipes.save_recipe("ref2v", {"label": "x", "lora": "none"}, "balanced")  # built-ins are read-only
        out = recipes.save_choices("ref2v", {"compare": ["balanced", "legacy_euler"], "hidden": ["upstream", "nope"],
                                             "default": "my_base_20", "av_recipe": None})
        assert out["compare"] == ["balanced", "legacy_euler"] and out["hidden"] == ["upstream"]
        assert out["default"] == "my_base_20" and out["av_recipe"] is None
        with pytest.raises(recipes.RecipeError):
            recipes.save_choices("ref2v", {"hidden": ["my_base_20"]})  # the default stays visible
        assert recipes.resolve("r2v", "upstream")["id"] == "upstream"  # hidden still resolves (old outputs, queue)
        recipes.delete_recipe("ref2v", "my_base_20")
        cat = recipes.catalog()["ref2v"]
        assert "my_base_20" not in cat["recipes"] and cat["default"] == "balanced"
        with pytest.raises(recipes.RecipeError):
            recipes.delete_recipe("ref2v", "balanced")
    finally:
        recipes.USER_FILE.unlink(missing_ok=True)


def test_a_family_waits_only_for_its_recipes_turbo(workspace, monkeypatch):
    from studio import provision

    monkeypatch.setattr(provision, "is_present", lambda e: "turbo_4step_v0.1" not in e["file"])
    _, missing = provision.family_ready("ref2v", turbo="ref2v_turbo_8step")
    assert "ref2v_turbo_4step_v01" not in missing  # still downloading, but this recipe doesn't use it
    ready, missing = provision.family_ready("ref2v", turbo="ref2v_turbo_4step_v01")
    assert not ready and "ref2v_turbo_4step_v01" in missing


@pytest.mark.parametrize("bad", [{"steps": 0}, {"strength": 5}, {"shift": [1]}, {"ref_image_size": "huge"}])
def test_bad_overrides_rejected(bad):
    with pytest.raises(recipes.RecipeError):
        recipes.resolve("r2v", "balanced", bad)


@pytest.mark.parametrize("names,expected", [
    (["MysticXXX_MMH3-V4.safetensors", "MysticXXX_MMH3-V4-ref2va.safetensors"], [("fl2v", "main"), ("ref2v", "main")]),
    (["minimax-h3-digicam.safetensors"], [("any", "main")]),
    (["style_visual.safetensors", "style_motion_helper.safetensors"], [("any", "main"), ("any", "helper")]),
    (["preference_lora.safetensors", "refined.safetensors"], [("any", "main"), ("any", "main")]),
    (["vagassist_e40.safetensors"], [("any", "main")]),
    (["H3_T2V_style.safetensors", "H3_Ref2V_style.safetensors"], [("fl2v", "main"), ("ref2v", "main")]),
    # CivitAI's camelCase renames
    (["baseMinimaxh3TurboMerge_comfyRef2vaPruned_int8.safetensors"], [("ref2v", "main")]),
    (["pinkcherryMinimaxH3_v15Fl2va_int8.safetensors"], [("fl2v", "main")]),
    (["mysticXxx_v4MotionHelper.safetensors"], [("any", "helper")]),
])
def test_classify_files(names, expected):
    got = civitai.classify_files([{"name": n} for n in names])
    assert [(f["family"], f["role"]) for f in got] == expected


def _catalog(workspace, entries):
    paths.ensure_dirs()
    util.write_yaml(loras.CATALOG, {"loras": entries})


def _touch_lora(name):
    p = loras.LORA_DIR / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")


def test_multi_file_lora_picks_file_per_family(workspace):
    _catalog(workspace, [{
        "version_id": 3266628, "nickname": "Mystic v4", "recommended_strength": 0.6,
        "files": [
            {"id": 1, "name": "MysticXXX_MMH3-V4.safetensors", "family": "fl2v", "role": "main", "install": True},
            {"id": 2, "name": "MysticXXX_MMH3-V4-ref2va.safetensors", "family": "ref2v", "role": "main", "install": True},
            {"id": 3, "name": "Mystic_motion.safetensors", "family": "any", "role": "helper", "install": True, "scale": 0.5},
        ]}])
    for n in ("MysticXXX_MMH3-V4.safetensors", "MysticXXX_MMH3-V4-ref2va.safetensors", "Mystic_motion.safetensors"):
        _touch_lora(n)
    fl, warn = loras.resolve_selection([{"key": "3266628", "strength": 0.6}], "fl2v")
    assert warn == []
    assert [(f["file"], f["strength"]) for f in fl] == [("MysticXXX_MMH3-V4.safetensors", 0.6), ("Mystic_motion.safetensors", 0.3)]
    r2, _ = loras.resolve_selection([{"key": "3266628", "strength": 0.6}], "ref2v")
    assert [f["file"] for f in r2] == ["MysticXXX_MMH3-V4-ref2va.safetensors", "Mystic_motion.safetensors"]


def test_per_file_strengths_are_independent(workspace):
    _catalog(workspace, [{
        "version_id": 5, "nickname": "Visual+helper",
        "files": [
            {"id": 1, "name": "vis.safetensors", "family": "any", "role": "main", "install": True},
            {"id": 2, "name": "help.safetensors", "family": "any", "role": "helper", "install": True, "scale": 0.5},
        ]}])
    _touch_lora("vis.safetensors")
    _touch_lora("help.safetensors")
    out, _ = loras.resolve_selection([{"key": "5", "strength": 1.0,
                                       "parts": {"vis.safetensors": 0.9, "help.safetensors": 0.5}}], "fl2v")
    assert {f["file"]: f["strength"] for f in out} == {"vis.safetensors": 0.9, "help.safetensors": 0.5}
    item = next(i for i in loras.listing()["items"] if i["key"] == "5")
    assert [a["name"] for a in item["active"]["fl2v"]] == ["vis.safetensors", "help.safetensors"]


def test_legacy_single_file_entry_and_untracked(workspace):
    _catalog(workspace, [{"version_id": 3224980, "nickname": "Digicam", "filename": "minimax-h3-digicam.safetensors"},
                         {"version_id": 9, "nickname": "R2V only", "files": [
                             {"id": 1, "name": "only_ref2va.safetensors", "family": "ref2v", "role": "main"}]}])
    _touch_lora("minimax-h3-digicam.safetensors")
    _touch_lora("only_ref2va.safetensors")
    _touch_lora("loose_file.safetensors")
    out, warn = loras.resolve_selection([{"key": "3224980", "strength": 1.2}, {"key": "9", "strength": 1},
                                         {"key": "loose_file.safetensors", "file": "loose_file.safetensors", "strength": 0.5}], "fl2v")
    assert [o["file"] for o in out] == ["minimax-h3-digicam.safetensors", "loose_file.safetensors"]
    assert warn and "R2V only" in warn[0]
    listing = {i["key"]: i for i in loras.listing()["items"]}
    assert listing["3224980"]["families"] == ["fl2v", "ref2v"]
    assert listing["9"]["families"] == ["ref2v"]
    assert listing["loose_file.safetensors"]["untracked"]


def test_merge_files_keeps_user_edits():
    old = [{"name": "a.safetensors", "family": "ref2v", "role": "helper", "install": False}]
    new = [{"id": 1, "name": "a.safetensors", "family": "any", "role": "main", "install": True},
           {"id": 2, "name": "b.safetensors", "family": "any", "role": "main", "install": True}]
    kept = loras._merge_files(old, new, keep_install=True)
    assert kept[0] == {"id": 1, "name": "a.safetensors", "family": "ref2v", "role": "helper", "install": False}
    assert kept[1]["install"] is True
    explicit = loras._merge_files(old, new)
    assert explicit[0]["install"] is True and explicit[0]["family"] == "ref2v"


def test_checkpoints_include_builtins_and_user(workspace):
    util.write_json(loras.CHECKPOINTS, {"items": [{"id": "civ1", "label": "Mine", "version_id": 1,
                                                   "files": {"fl2v": "diffusion_models/mine.safetensors"}}]})
    ids = {c["id"]: c for c in loras.checkpoints()}
    assert {"prism", "triprism", "stock", "civ1"} <= set(ids) and "eros" not in ids
    assert loras.checkpoint_file("stock", "ref2v").endswith("ref2va_pruned_int8_convrot.safetensors")
    assert loras.checkpoint_file("civ1", "ref2v") is None


def test_legacy_record_normalization():
    legacy = {"mode": "r2v", "prompt_mode": "auto", "prompt_idea": "idea", "actual_prompt": "full prompt",
              "aspect_ratio": "2:3 (Portrait Photo)", "megapixels": 0.8, "duration": 7, "seed": 5,
              "refs": [{"kind": "image", "file": "a.png"}], "loras": [{"filename": "x.safetensors", "strength": 0.4}],
              "base_checkpoint": "eros_beta5_int8", "generation_profile": "fast"}
    n = library.normalize_record(legacy)
    assert n["aspect"] == "2:3" and n["prompt"] == "full prompt" and n["idea"] == "idea"
    assert n["checkpoint"] == "stock" and n["loras"][0]["file"] == "x.safetensors"
    assert n["recipe_id"] == "balanced"  # the old fast R2V recipe maps to balanced, never back to the drift


def test_library_reads_legacy_files(workspace):
    out = paths.OUTPUT / "MMH3"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("T2V_00001.mp4", "T2V_00001-audio.mp4", "T2V_00001.png", "R2V_00002-audio.mp4"):
        (out / name).write_bytes(b"x")
    util.write_json(library.LEGACY_META, {"MMH3/T2V_00001-audio.mp4": {"mode": "t2v", "prompt": "p"}})
    util.write_json(library.LIBRARY_FILE, {"groups": ["Keepers"], "videos": {"MMH3/T2V_00001-audio.mp4": {"favorite": True, "group": "Keepers"}}})
    library.refresh_index()
    items = {i["file"]: i for i in library.outputs()["items"]}
    assert "MMH3/T2V_00001.mp4" not in items  # silent twin hidden
    assert items["MMH3/T2V_00001-audio.mp4"]["favorite"] and items["MMH3/T2V_00001-audio.mp4"]["preview"] == "MMH3/T2V_00001.png"
    assert items["MMH3/R2V_00002-audio.mp4"]["mode"] == "r2v"
    library.update_output("MMH3/R2V_00002-audio.mp4", favorite=True, group="New")
    lib = json.loads(library.LIBRARY_FILE.read_text())
    assert lib["groups"] == ["Keepers", "New"]


def test_paths_cannot_escape(workspace):
    for bad in ("../x", "../../etc/passwd", "MMH3/../../x"):
        with pytest.raises(library.LibraryError):
            library.safe_rel(paths.OUTPUT, bad)
    # an absolute path is treated as relative to the root, never as the real /etc
    assert library.safe_rel(paths.OUTPUT, "/etc/passwd") == (paths.OUTPUT / "etc/passwd").resolve()


def test_alternate_copies_are_never_stacked(workspace):
    """fp16 + fp32 of the same LoRA: only one main file loads per mode."""
    files = civitai.classify_files([{"name": "thing_fp16.safetensors", "primary": True},
                                    {"name": "thing_fp32.safetensors", "primary": False},
                                    {"name": "thing_ref2va.safetensors", "primary": False}])
    assert [f["suggested"] for f in files] == [True, False, True]
    _catalog(workspace, [{"version_id": 77, "nickname": "Thing", "files": [
        {"id": 1, "name": "thing_fp16.safetensors", "family": "fl2v", "role": "main", "primary": True},
        {"id": 2, "name": "thing_fp32.safetensors", "family": "fl2v", "role": "main"},
        {"id": 3, "name": "thing_ref2va.safetensors", "family": "ref2v", "role": "main"},
        {"id": 4, "name": "thing_motion.safetensors", "family": "any", "role": "helper"}]}])
    for n in ("thing_fp16.safetensors", "thing_fp32.safetensors", "thing_ref2va.safetensors", "thing_motion.safetensors"):
        _touch_lora(n)
    fl, _ = loras.resolve_selection([{"key": "77", "strength": 1}], "fl2v")
    assert [f["file"] for f in fl] == ["thing_fp16.safetensors", "thing_motion.safetensors"]
    r2, _ = loras.resolve_selection([{"key": "77", "strength": 1}], "ref2v")
    assert [f["file"] for f in r2] == ["thing_ref2va.safetensors", "thing_motion.safetensors"]


def test_memory_reads_tightest_cgroup_limit(tmp_path, monkeypatch):
    from studio import memory

    outer, inner = tmp_path / "outer", tmp_path / "outer/inner"
    inner.mkdir(parents=True)
    (outer / "memory.max").write_text(str(100 * 1024 ** 3))
    (outer / "memory.current").write_text(str(10 * 1024 ** 3))
    (outer / "memory.stat").write_text("inactive_file 0\n")
    (inner / "memory.max").write_text(str(20 * 1024 ** 3))
    (inner / "memory.current").write_text(str(9 * 1024 ** 3))
    (inner / "memory.stat").write_text(f"anon 1\ninactive_file {4 * 1024 ** 3}\n")
    monkeypatch.setattr(memory, "_cgroup_dirs", lambda: [str(inner), str(outer)])
    monkeypatch.setattr(memory.os, "sysconf", lambda k: {"SC_PAGE_SIZE": 4096, "SC_PHYS_PAGES": 2 ** 30}[k])
    m = memory.read()
    assert m.limited and round(m.limit / 1024 ** 3) == 20 and round(m.used / 1024 ** 3) == 5
    assert memory.cache_headroom_gb("auto") == 12.0 and memory.cache_headroom_gb(24) == 24.0


def test_prompt_writer_payload_and_parsing(workspace, monkeypatch):
    """T2V/I2V drafting: system prompt, idea + format block, image attached, fences stripped."""
    import asyncio

    from aiohttp import web

    from studio import prompting

    seen = {}

    async def handler(request):
        seen.update(await request.json())
        seen["auth"] = request.headers.get("Authorization")
        return web.json_response({"choices": [{"message": {"content": "```\nintegrated_multimodal_description: ok\n```"}}]})

    async def run():
        app = web.Application()
        app.router.add_post("/chat", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        monkeypatch.setattr(prompting, "OPENROUTER_URL", f"http://127.0.0.1:{port}/chat")
        try:
            from PIL import Image

            img = paths.INPUT / "mmh3/start.png"
            img.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32)).save(img)
            return await prompting.write({"mode": "i2v", "idea": "she smiles", "aspect": "9:16", "megapixels": 0.7,
                                          "duration": 5, "start_image": "mmh3/start.png"})
        finally:
            await runner.cleanup()

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    text = asyncio.run(run())
    # the I2VA alignment line is Studio's, even when the model leaves it out
    assert text == ("For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully "
                    "referenced.\n\nintegrated_multimodal_description: ok")
    assert seen["auth"] == "Bearer sk-or-test"
    assert seen["messages"][0]["role"] == "system" and "Image-to-Video" in seen["messages"][0]["content"]
    user = seen["messages"][1]["content"]
    assert user[0]["text"].startswith("USER DIRECTION:\nshe smiles")
    assert "frame: 640 x 1152" in user[0]["text"] and "duration: 5.17 seconds" in user[0]["text"]
    assert user[1]["text"].startswith("<Picture 1>, the first frame")
    assert user[2]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def _i2v(**kw):
    return {"mode": "i2v", "aspect": "9:16", "megapixels": 0.7, "duration": 5, **kw}


def test_keyframe_task_picks_the_guides_prompt():
    from studio import prompting

    prompts = prompting.system_prompts()
    for job, key in ((_i2v(start_image="a.png"), "i2v_auto"), (_i2v(start_image="a.png", end_image="b.png"), "fl2v_auto"),
                     (_i2v(end_image="b.png"), "l2v_auto"), ({"mode": "t2v"}, "t2v_auto"), ({"mode": "r2v"}, "r2v_auto")):
        assert prompting._system_prompt_for(job, prompts) == prompts[key]
    assert {"t2v_auto", "i2v_auto", "fl2v_auto", "l2v_auto", "r2v_auto", "refine"} <= set(prompts)


def test_alignment_line_tracks_frames_shots_and_length():
    from studio import prompting

    body = "integrated_multimodal_description: [Shot 1] a. [Shot 2] At 00:03.000, b.\n\noverall_soundscape: x\n\nnon_diegetic_music: N/A"
    fl = prompting.align_keyframes(_i2v(start_image="a.png", end_image="b.png", duration=8), body)
    assert fl.startswith("How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the "
                         "0.00-second mark of the target video; Picture 2 (from Shot 2) aligns with the 8.00-second mark")
    l2 = prompting.align_keyframes(_i2v(end_image="b.png", duration=6), body)
    assert l2.startswith("How the reference pictures align with the target video — <Picture 1> (from [Shot 2]) aligns with the 6.58-second mark")
    # an existing (stale) line is replaced, not stacked; idempotent
    again = prompting.align_keyframes(_i2v(end_image="b.png", duration=10), l2)
    assert again.count("How the reference pictures") == 1 and "10.12-second mark" in again
    assert prompting.align_keyframes(_i2v(end_image="b.png", duration=10), again) == again
    # free-form prompts and other modes are left alone
    assert prompting.align_keyframes(_i2v(start_image="a.png"), "she waves") == "she waves"
    assert prompting.align_keyframes({"mode": "t2v", "duration": 5}, body) == body


def test_edited_prompts_go_stale_when_defaults_move_on(workspace):
    from studio import prompting

    user = paths.CONFIG / "system_prompts.yaml"
    util.write_yaml(user, {"prompts": {"t2v_auto": "my old t2v prompt"}})  # saved before versions existed
    try:
        assert prompting.system_prompts()["t2v_auto"] != "my old t2v prompt"
        assert prompting.stale_prompts() == {"t2v_auto": "my old t2v prompt"}
        prompting.save_system_prompt("t2v_auto", "my new t2v prompt")
        assert prompting.system_prompts()["t2v_auto"] == "my new t2v prompt"
        assert prompting.stale_prompts() == {}
    finally:
        user.unlink(missing_ok=True)


def test_refine_sends_prompt_request_rules_and_frames(workspace, monkeypatch):
    import asyncio

    from studio import prompting

    sent = {}

    async def fake(messages, cfg, key):
        sent["messages"] = messages
        return "integrated_multimodal_description: [Shot 1] at night.\n\noverall_soundscape: x\n\nnon_diegetic_music: N/A"

    from PIL import Image

    img = paths.INPUT / "mmh3/end.png"
    img.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32)).save(img)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setattr(prompting, "_openrouter", fake)
    out = asyncio.run(prompting.refine(_i2v(end_image="mmh3/end.png"), "integrated_multimodal_description: [Shot 1] by day.",
                                       "make it night"))
    assert out.startswith("How the reference pictures align with the target video — <Picture 1> (from [Shot 1])")
    system, user = sent["messages"][0]["content"], sent["messages"][1]["content"]
    prompts = prompting.system_prompts()
    assert system.startswith(prompts["refine"]) and prompts["l2v_auto"] in system
    assert "CHANGE REQUEST:\nmake it night" in user[0]["text"] and "CURRENT PROMPT:\nintegrated_multimodal_description: [Shot 1] by day." in user[0]["text"]
    assert user[1]["text"].startswith("<Picture 1>, the last frame") and user[2]["type"] == "image_url"
    with pytest.raises(prompting.PromptError):
        asyncio.run(prompting.refine({"mode": "t2v"}, "", "make it night"))


def test_new_outputs_until_seen(workspace):
    import time

    out = paths.OUTPUT / "MMH3"
    out.mkdir(parents=True, exist_ok=True)
    library.SEEN_FILE.unlink(missing_ok=True)
    old = out / "T2V_09001-audio.mp4"
    old.write_bytes(b"x")
    library._seen()  # first look sets the baseline: what's already there isn't "new"
    time.sleep(0.02)
    fresh = out / "T2V_09002-audio.mp4"
    fresh.write_bytes(b"x")
    library.refresh_index()
    items = {i["file"]: i for i in library.outputs()["items"]}
    assert items["MMH3/T2V_09001-audio.mp4"]["new"] is False and items["MMH3/T2V_09002-audio.mp4"]["new"] is True
    library.mark_seen(["MMH3/T2V_09002-audio.mp4"])
    assert not any(i["new"] for i in library.outputs()["items"])
    (out / "T2V_09003-audio.mp4").write_bytes(b"x")
    library.refresh_index()
    assert library.outputs()["new"] == 1
    library.mark_seen([], everything=True)
    assert library.outputs()["new"] == 0
    with pytest.raises(library.LibraryError):
        library.mark_seen(["../../etc/passwd"])


def test_quick_install_loras_skip_boot_sync(workspace, monkeypatch):
    queued = []
    monkeypatch.setattr(loras, "_enqueue", lambda item: queued.append(item))
    files = [{"id": 1, "name": "q.safetensors", "family": "any", "role": "main", "install": True}]
    _catalog(workspace, [{"version_id": 11, "nickname": "Quick", "auto_install": False, "files": files},
                         {"version_id": 12, "nickname": "Auto", "files": [{**files[0], "id": 2, "name": "a.safetensors"}]}])
    loras.sync()
    assert [j["file"]["name"] for kind, j in queued if kind == "lora"] == ["a.safetensors"]
    item = next(i for i in loras.listing()["items"] if i["key"] == "11")
    assert item["auto_install"] is False and item["files"][0]["state"] == "available"
    queued.clear()
    loras.install("11")
    assert [j["file"]["name"] for kind, j in queued] == ["q.safetensors"]
    # uninstall deletes the files and keeps it under quick install
    _touch_lora("a.safetensors")
    loras.uninstall("12")
    assert not (loras.LORA_DIR / "a.safetensors").exists()
    assert next(e for e in loras.catalog() if e["version_id"] == 12)["auto_install"] is False


def test_retired_recommended_loras_leave_quick_install_once(workspace):
    loras.SEED_PRUNED.unlink(missing_ok=True)
    _catalog(workspace, [
        {"version_id": 3260276, "nickname": "Mystic XXX v3", "auto_install": False, "filename": "never_got.safetensors"},
        {"version_id": 3224980, "nickname": "Digicam", "auto_install": False, "filename": "digi_have.safetensors"},
        {"version_id": 3266628, "nickname": "Mystic v4", "auto_install": True, "filename": "v4.safetensors"},
        {"version_id": 777, "nickname": "Mine", "auto_install": False}])
    _touch_lora("digi_have.safetensors")
    loras.ensure_seeded()
    kept = {e["version_id"] for e in loras.catalog()}
    assert kept == {3224980, 3266628, 777}  # installed, set to download, or not from the old seed
    loras.upsert({"version_id": 3260276, "auto_install": False})  # re-added later by you: stays
    loras.ensure_seeded()
    assert 3260276 in {e["version_id"] for e in loras.catalog()}


def test_a_new_volume_gets_no_recommended_loras(workspace):
    loras.CATALOG.unlink(missing_ok=True)
    loras.ensure_seeded()
    assert loras.catalog() == []


def _vhs_next(folder, prefix):
    """VideoHelperSuite's VideoCombine counter, copied: highest <prefix>_<n>... file + 1."""
    import os
    import re

    m = re.compile(f"{re.escape(prefix)}_(\\d+)\\D*\\..+", re.IGNORECASE)
    return max([int(x.group(1)) for f in os.listdir(folder) for x in [m.fullmatch(f)] if x], default=0) + 1


def test_deleting_the_newest_clip_never_frees_its_name(workspace):
    folder = paths.OUTPUT / "NUMS"
    folder.mkdir(parents=True, exist_ok=True)
    for n in (1, 2, 3):
        for name in (f"T2V_{n:05d}-audio.mp4", f"T2V_{n:05d}.png", f"T2V_{n:05d}-audio.mp4.h3.json"):
            (folder / name).write_bytes(b"x")
    library.delete_output("NUMS/T2V_00003-audio.mp4")
    library.delete_output("NUMS/T2V_00002-audio.mp4")
    assert _vhs_next(folder, "T2V") == 4, "a new render must not reuse a deleted clip's name"
    markers = [f for f in __import__("os").listdir(folder) if f.endswith(library.RESERVED_SUFFIX)]
    assert markers == ["T2V_00003-number-reserved.txt"]  # one marker per prefix, at the highest number
    assert all(i["file"].endswith(".mp4") for i in library.outputs()["items"])  # markers never show in the Library
    (folder / "T2V_00004-audio.mp4").write_bytes(b"x")  # the next render lands; deleting an older clip
    library.delete_output("NUMS/T2V_00001-audio.mp4")
    assert not [f for f in __import__("os").listdir(folder) if f.endswith(library.RESERVED_SUFFIX)]  # 4 holds the count
    assert _vhs_next(folder, "T2V") == 5


def test_job_finishing_during_the_history_poll_is_not_left_running(workspace, monkeypatch):
    """The websocket can report success while the 10 s history fallback is mid-request. That must
    not raise (InvalidStateError) and strand the job as "running" while the queue moves on."""
    import asyncio

    from studio import jobs

    class FakeComfy:
        def on_event(self, cb):
            pass

        async def history(self, pid):
            await runner._on_event("execution_success", {"prompt_id": pid})  # lands mid-request
            return {"status": {"completed": True, "status_str": "success"}}

    monkeypatch.setattr(jobs, "POLL_SECONDS", 0.01)
    runner = jobs.Runner(FakeComfy())
    finalized = []

    async def fake_finalize(job):
        finalized.append(job["id"])
        runner._touch(job, status="done")

    async def nothing():
        return None

    monkeypatch.setattr(runner, "_finalize", fake_finalize)
    monkeypatch.setattr(runner, "_after_job", nothing)
    job = {"id": "j1", "status": "running", "prompt_id": "p1", "created": 1.0}
    runner.jobs[job["id"]] = job
    asyncio.run(runner._await_completion(job))
    assert job["status"] == "done" and finalized == ["j1"]


def test_a_crash_while_running_a_job_never_leaves_it_running(workspace, monkeypatch):
    import asyncio

    from studio import jobs

    class FakeComfy:
        def on_event(self, cb):
            pass

    runner = jobs.Runner(FakeComfy())
    job = {"id": "j2", "status": "queued", "created": 1.0, "prompt": "x"}
    runner.jobs[job["id"]] = job

    async def boom(j):
        runner._touch(j, status="running", prompt_id="p2")
        raise RuntimeError("something unexpected")

    monkeypatch.setattr(runner, "_run", boom)
    asyncio.run(runner._run_one(job))
    assert job["status"] == "failed" and "something unexpected" in job["error"]


def test_version_name_decides_when_no_file_says():
    files = civitai.classify_files([{"name": "heptagram_turboV10_int8.safetensors"},
                                    {"name": "heptagram_turboV10_bf16.safetensors"}], "Comfy Ref2va Pruned")
    assert [f["family"] for f in files] == ["ref2v", "ref2v"]
    files = civitai.classify_files([{"name": "minimax-h3-digicam.safetensors"}], "[T2V/Ref2V] [Beta] V0.1")
    assert files[0]["family"] == "any"  # a version made for both modes stays usable in both
    files = civitai.classify_files([{"name": "x.safetensors"}, {"name": "x_ref2va.safetensors"}], "Ref2va")
    assert [f["family"] for f in files] == ["fl2v", "ref2v"]  # a file's own hint wins


def test_checkpoint_files_cover_civitais_file_types():
    """CivitAI now labels checkpoint weights "Diffusion Model"; GGUF versions shouldn't look empty."""
    v = civitai.normalize_version({"id": 1, "name": "beta6", "files": [
        {"id": 1, "name": "h3ErosMax_beta6_int8.safetensors", "type": "Diffusion Model", "sizeKB": 1},
        {"id": 2, "name": "h3ErosMax_beta6_bf16.safetensors", "type": "Diffusion Model", "primary": True},
        {"id": 3, "name": "minimax_h3_video_vae_fp16.safetensors", "type": "VAE"},
        {"id": 4, "name": "workflow.json", "type": "Workflow"},
        {"id": 5, "name": "h3_q80.gguf", "type": "Model"},
        {"id": 6, "name": "unet.safetensors", "type": "UNet"}]})
    names = [f["name"] for f in v["files"]]
    assert names == ["h3ErosMax_beta6_bf16.safetensors", "h3ErosMax_beta6_int8.safetensors", "unet.safetensors", "h3_q80.gguf"]
    gguf = v["files"][-1]
    assert gguf["unsupported"] and not gguf["suggested"]


def _model(mid, name, creator="someone", tags=(), version="v1", words=(), files=("a.safetensors",)):
    return {"id": mid, "name": name, "type": "LORA", "creator": creator, "tags": list(tags), "versions": [
        {"id": mid * 10, "name": version, "base_model": "MiniMax H3", "trained_words": list(words),
         "files": [{"id": 1, "name": f} for f in files]}]}


def test_local_search_matches_inside_names_and_other_fields():
    items = [_model(1, "H3 Eros Max"), _model(2, "PinkCherry MiniMax H3 hybrid"),
             _model(3, "Side Riding", creator="erosfan"), _model(4, "Digicam Y2K", words=["y2kdigicam"]),
             _model(5, "Cherry Blossom Style"), _model(6, "Unrelated", files=["camRig_v2.safetensors"])]
    names = lambda q: [m["name"] for m in civitai.rank(items, q)]  # noqa: E731
    assert names("eros") == ["H3 Eros Max", "Side Riding"]  # name before creator
    assert names("cherry") == ["PinkCherry MiniMax H3 hybrid", "Cherry Blossom Style"]  # a word in either; newest first
    assert names("pink cherry") == ["PinkCherry MiniMax H3 hybrid"]
    assert names("y2kdigicam") == ["Digicam Y2K"]
    assert names("rig") == ["Unrelated"]  # camelCase file names count
    assert names("eros max")[0] == "H3 Eros Max"
    assert names("") == [m["name"] for m in items]  # empty query: newest first, as listed


def test_h3_search_pages_through_the_cached_listing(monkeypatch):
    calls = []

    def fake_get(path, params=None, auth=True, timeout=30):
        calls.append(dict(params))
        page = 0 if "cursor" not in dict(params) else 1
        items = [{"id": page * 100 + i, "name": f"Style {page * 100 + i}", "type": "LORA",
                  "modelVersions": [{"id": i, "name": "v", "baseModel": "MiniMax H3" if i % 2 == 0 else "Wan",
                                     "files": [{"id": 1, "name": "s.safetensors", "type": "Model"}]}]}
                 for i in range(30)]
        return {"items": items, "metadata": {"nextCursor": None if page else "c1"}}

    monkeypatch.setattr(civitai, "_get", fake_get)
    monkeypatch.setattr(civitai, "_index", {})
    first = civitai.search("style", "lora")
    assert len(calls) == 2 and first["total"] == 30 and len(first["items"]) == 20 and first["next"] == "20"
    rest = civitai.search("style", "lora", cursor=first["next"])
    assert len(calls) == 2 and len(rest["items"]) == 10 and rest["next"] is None  # served from the cache
    assert all(v["base_model"] == "MiniMax H3" for m in first["items"] + rest["items"] for v in m["versions"])


def test_installs_never_pick_up_gguf_files(monkeypatch):
    monkeypatch.setattr(civitai, "_get", lambda path, **kw: {"id": 9, "name": "v6", "files": [
        {"id": 1, "name": "x_q80.gguf", "type": "Model", "primary": True},
        {"id": 2, "name": "x_int8.safetensors", "type": "Diffusion Model"}]})
    assert [f["id"] for f in civitai.version(9)["files"]] == [2]


def test_prompt_lab_asks_openrouter_the_way_studio_does():
    """scripts/prompt_lab.py is standalone, so it carries copies of Studio's prompt rules.
    If this fails after editing config/system_prompts.yaml: python scripts/prompt_lab_sync.py"""
    import importlib.util

    from studio import graph, prompting

    spec = importlib.util.spec_from_file_location("prompt_lab", paths.IMAGE_ROOT / "scripts" / "prompt_lab.py")
    lab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lab)
    assert lab.PROMPTS == util.image_yaml("system_prompts.yaml")["prompts"]
    for d in (1, 5, 6, 15):
        for frames in ((1, 0), (1, 1), (0, 1)):
            job = {"mode": "i2v", "duration": d, "aspect": "16:9", "megapixels": 0.9,
                   "start_image": "a" if frames[0] else None, "end_image": "b" if frames[1] else None}
            ljob = {**job, "start": {"data": "x"} if frames[0] else None, "end": {"data": "y"} if frames[1] else None}
            assert lab.format_block(ljob) == prompting.format_block(job)
            body = "integrated_multimodal_description: [Shot 1] a. [Shot 2] b."
            assert lab.align_keyframes(ljob, body) == prompting.align_keyframes(job, body)
    refs = [{"kind": "image"}, {"kind": "video"}, {"kind": "audio"}, {"kind": "video", "use_soundtrack": False}]
    assert lab.reference_tags(refs) == graph.reference_tags(refs)
    content = lab._r2v_content({"mode": "r2v", "idea": "x", "duration": 5, "refs": [
        {"kind": "video", "name": "v.mp4", "data": "data:video/mp4;base64,AA==", "use_soundtrack": True}]})
    assert "<Video 1> <Audio 1>: v.mp4\n  (<Audio 1>: the soundtrack inside <Video 1>)" in content[0]["text"]
    assert content[1]["text"] == "video_reference <Video 1> (v.mp4) - the next video, whole:"


def _runner_with_memory(monkeypatch, fraction):
    from studio import jobs, memory

    class FakeComfy:
        def __init__(self):
            self.frees = []

        def on_event(self, cb):
            pass

        async def free(self, unload_models, free_memory=True):
            self.frees.append((unload_models, free_memory))

    monkeypatch.setattr(jobs.memory, "read", lambda: memory.Memory(limit=100, used=int(fraction * 100), raw=100, limited=True))
    return jobs.Runner(FakeComfy())


def test_a_big_checkpoint_stays_loaded_between_prompts(workspace, monkeypatch):
    """ComfyUI's /free with free_memory resets its node cache, which holds the loaded model:
    trimming after every job made a 20-40 GB checkpoint reload from disk on every prompt."""
    import asyncio

    from studio import loras

    monkeypatch.setattr(loras, "checkpoint_file", lambda ck, fam: f"diffusion_models/{ck}.safetensors")
    runner = _runner_with_memory(monkeypatch, 0.80)
    runner.resident = ("ref2v", "diffusion_models/civ1.safetensors")
    asyncio.run(runner._after_job())  # nothing queued: your next prompt reuses it
    runner.jobs["n"] = {"id": "n", "status": "queued", "created": 1.0, "family": "ref2v", "checkpoint": "civ1"}
    asyncio.run(runner._after_job())  # same checkpoint queued next
    assert runner.comfy.frees == [] and runner.resident is not None
    runner.jobs["n"]["checkpoint"] = "stock"
    asyncio.run(runner._after_job())  # a different model next: trimming costs nothing extra
    assert runner.comfy.frees == [(False, True)] and runner.resident is None


def test_idle_unload_waits_for_a_real_pause(workspace, monkeypatch):
    import asyncio

    from studio import jobs

    runner = _runner_with_memory(monkeypatch, 0.90)
    unloads = []

    async def fake_unload():
        unloads.append(1)

    monkeypatch.setattr(runner, "_unload_all", fake_unload)
    runner._last_finished = jobs._now() - 30
    asyncio.run(runner._idle_housekeeping())
    assert unloads == []
    runner._last_finished = jobs._now() - 3600
    asyncio.run(runner._idle_housekeeping())
    assert unloads == [1]


def test_switch_note_says_what_is_unloaded_and_why(workspace):
    from studio import jobs

    class FakeComfy:
        def on_event(self, cb):
            pass

    r = jobs.Runner(FakeComfy())
    r.resident = ("fl2v", "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    r.resident_job = {"id": "a", "mode": "i2v", "at": jobs._now() - 300}
    note = r._switch_note(("ref2v", "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"))
    assert note == "Unloading the T2V/I2V models (loaded by your Image clip 5 min ago) to load R2V"
    r.resident = ("ref2v", "diffusion_models/stock.safetensors")
    r.resident_job = {"id": "b", "mode": "r2v", "at": jobs._now()}
    assert r._switch_note(("ref2v", "diffusion_models/eros.safetensors")) == \
        "Switching base model: stock → eros (loaded by your Reference clip just now)"


def test_a_restart_clears_a_stale_switching_note(workspace):
    import asyncio

    from studio import jobs, util

    class FakeComfy:
        def on_event(self, cb):
            pass

    util.write_json(jobs.JOBS_FILE, {"jobs": [{"id": "s1", "status": "unloading", "created": 1.0, "stage": "unloading previous models",
                                               "note": "Switching fl2v → ref2v"}]})
    r = jobs.Runner(FakeComfy())

    async def go():
        await r.start()
        await r.stop()
    asyncio.run(go())
    assert (r.jobs["s1"]["status"], r.jobs["s1"]["note"]) == ("queued", "")
    jobs.JOBS_FILE.unlink(missing_ok=True)


def test_continuation_cuts_the_tail_and_frames_for_continue_and_loop(workspace):
    import subprocess

    from studio import media

    out = paths.OUTPUT / "MMH3" / "R2V_00777-audio.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x112:rate=24:duration=5",
                    "-f", "lavfi", "-i", "sine=frequency=330:duration=5", "-shortest", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", str(out)], check=True)
    r = library.continuation("MMH3/R2V_00777-audio.mp4", "output", seconds=2, sound=True, loop=True)
    seg = media.probe(paths.INPUT / r["video"])
    assert abs(seg["duration"] - 2.0) < 0.15 and seg["has_audio"] and r["has_audio"]
    assert (paths.INPUT / r["last_frame"]).stat().st_size > 0 and (paths.INPUT / r["first_frame"]).stat().st_size > 0
    meta = library._asset_meta()
    assert meta[r["video"]]["nickname"] == "R2V_00777-audio · last 2s" and meta[r["video"]]["has_audio"] is True
    mute = library.continuation("MMH3/R2V_00777-audio.mp4", "output", seconds=99, sound=False)
    assert "first_frame" not in mute and not mute["has_audio"] and mute["seconds"] <= 5.1
    assert not media.probe(paths.INPUT / mute["video"])["has_audio"]
    with pytest.raises(library.LibraryError):
        library.continuation(r["last_frame"], "input")  # a picture can't be continued


def test_prism_checkpoints_and_r2v_essentials_download_first(workspace):
    from studio import provision

    for ck in ("prism", "triprism"):
        assert loras.checkpoint_file(ck, "fl2v") == loras.checkpoint_file(ck, "ref2v")
    assert loras.checkpoint_file("triprism", "ref2v").endswith("TriPRISM_TurboFusion_realism_int8_convrot.safetensors")
    models = provision.manifest()["models"]
    core = [(mid, e) for mid, e in models.items() if e.get("group", "core") == "core"]
    core.sort(key=lambda t: (-float(t[1].get("priority", 0)), float(t[1].get("min_mb", 0))))
    first = [mid for mid, _ in core[:6]]
    assert set(first) == {"video_vae", "audio_vae", "taeh3", "text_encoder", "prism_int8", "triprism_turbofusion_int8"}
    assert all(models[m]["group"] == "core" for m in first)


def test_a_prism_job_doesnt_wait_for_the_stock_model(workspace):
    from studio import provision

    models = provision.manifest()["models"]
    for mid in ("video_vae", "audio_vae", "text_encoder", "prism_int8"):
        p = paths.MODELS / models[mid]["file"]
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            f.truncate(int((models[mid]["min_mb"] + 1) * 1024 * 1024))  # sparse
    stock = paths.MODELS / models["ref2va_int8"]["file"]
    stock.unlink(missing_ok=True)
    ready, missing = provision.family_ready("ref2v", "prism", None)
    assert ready, missing
    ready, missing = provision.family_ready("ref2v", "stock", None)
    assert not ready and "ref2va_int8" in missing


def test_picking_a_checkpoint_offers_its_own_recipe_in_batches(workspace):
    from studio import batches

    item = {"mode": "r2v", "recipe": {"id": None}, "refs": [{"kind": "video"}]}
    fields, reason, label = batches._recipe_fields(item, "ref2v", {"checkpoint": "triprism", "recipe": {}})
    assert fields["recipe_id"] == "triprism" and not reason  # not the A/V recipe: the checkpoint's own
    fields, _, _ = batches._recipe_fields(item, "ref2v", {"checkpoint": "stock", "recipe": {}})
    assert fields["recipe_id"] == recipes.catalog()["ref2v"]["av_recipe"]


def test_sage_probe_is_redone_for_a_new_image_and_skipped_without_the_package(workspace, monkeypatch):
    import importlib.util

    from studio import __version__, supervisor

    monkeypatch.setattr(supervisor.memory, "gpu", lambda: {"name": "RTX TEST"})
    util.write_json(supervisor.SAGE_FILE, {"gpu": "RTX TEST", "ok": True})  # an old image's answer
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None if n == "sageattention" else real(n, *a))
    assert supervisor.sage_ok({}) is False  # not installed: never pass --use-sage-attention
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: object() if n == "sageattention" else real(n, *a))
    calls = []

    class Done:
        returncode, stdout, stderr = 0, "ok sm90", ""

    monkeypatch.setattr(supervisor.subprocess, "run", lambda *a, **k: calls.append(1) or Done())
    assert supervisor.sage_ok({}) is True and calls == [1]  # cached for another image: probed again
    assert supervisor.sage_ok({}) is True and calls == [1]  # cached for this image: reused
    assert util.read_json(supervisor.SAGE_FILE)["image"] == __version__


def test_restart_comfy_drops_the_cached_scheduler_lists(workspace):
    """A node pack like RES4LYF adds schedulers; Studio must not keep serving the old lists."""
    import asyncio

    from aiohttp.test_utils import make_mocked_request

    from studio import server
    from studio.comfy import Comfy

    class FakeComfy(Comfy):
        def __init__(self):
            super().__init__("http://127.0.0.1:1")
            self.reads = 0

        async def _req(self, method, path, **kw):
            self.reads += 1
            names = ["simple", "beta"] + (["beta57"] if self.reads > 1 else [])
            return {"BasicScheduler": {"input": {"required": {"scheduler": [names]}}}}

    class Runner:
        jobs = {}
        resident = ("ref2v", "x")

    comfy = FakeComfy()
    app = {"comfy": comfy, "runner": Runner()}

    async def go():
        assert "beta57" not in await comfy.choices("BasicScheduler", "scheduler")
        assert "beta57" not in await comfy.choices("BasicScheduler", "scheduler")  # cached
        req = make_mocked_request("POST", "/api/system/restart-comfy", match_info={"action": "restart-comfy"}, app=app)
        await server.system_action(req)
        assert "beta57" in await comfy.choices("BasicScheduler", "scheduler")  # re-read from ComfyUI
    asyncio.run(go())
    assert comfy.reads == 2 and (paths.STATE / "restart_comfy.request").exists()
    (paths.STATE / "restart_comfy.request").unlink()


def test_dockerfile_and_ci_commit_pins_match():
    import re

    root = Path(__file__).resolve().parent.parent
    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
    workflow = (root / ".github" / "workflows" / "studio.yml").read_text(encoding="utf-8")

    wf_pins = dict(re.findall(r"^\s*(COMFY_COMMIT|REFPACK_COMMIT|KJ_COMMIT|VHS_COMMIT|RES4LYF_COMMIT):\s*([0-9a-f]+)", workflow, re.M))
    assert set(wf_pins) == {"COMFY_COMMIT", "REFPACK_COMMIT", "KJ_COMMIT", "VHS_COMMIT", "RES4LYF_COMMIT"}
    assert wf_pins["COMFY_COMMIT"] in dockerfile
    for key, repo in (("KJ_COMMIT", "ComfyUI-KJNodes"), ("VHS_COMMIT", "ComfyUI-VideoHelperSuite"),
                      ("REFPACK_COMMIT", "ComfyUI-MiniMaxRefPack"), ("RES4LYF_COMMIT", "RES4LYF")):
        m = re.search(rf"install_node\s+{re.escape(repo)}\s+\S+\s+([0-9a-f]+)", dockerfile)
        assert m and m.group(1) == wf_pins[key], f"{key} mismatch between Dockerfile and studio.yml"


def test_library_soundtrack_default_rejects_path_traversal(workspace):
    with pytest.raises(library.LibraryError):
        library.use_soundtrack_default("../outside.mp4")
    with pytest.raises(library.LibraryError):
        library.use_soundtrack_default("sub/../../outside.mp4")


def test_media_probe_returns_empty_on_ffprobe_failure(workspace, monkeypatch):
    class Failed:
        returncode = 1
        stdout = ""

    monkeypatch.setattr(media.subprocess, "run", lambda *a, **k: Failed())
    assert media.probe(workspace / "missing.mp4") == {}


def test_util_image_yaml_isolated_copy_and_atomic_write(workspace):
    a = util.image_yaml("recipes.yaml")
    b = util.image_yaml("recipes.yaml")
    a["_mutated"] = True
    assert "_mutated" not in b
    target = workspace / "atomic_test.yaml"
    util.write_yaml(target, {"k": "v"})
    assert util.read_yaml(target) == {"k": "v"}
    assert not list(workspace.glob(".atomic_test.yaml.*.tmp"))


def test_sources_hf_url_encoding_and_datasets(monkeypatch):
    from studio import sources

    url = sources._hf_url({"repo": "datasets/user/repo", "revision": "main branch"}, "sub/my model v1.safetensors")
    assert url == "https://huggingface.co/datasets/user/repo/resolve/main%20branch/sub/my%20model%20v1.safetensors"

    seen = []

    class FakeResp:
        status_code = 200
        def json(self):
            return [{"type": "file", "path": "dir/cool model.safetensors", "size": 1024 * 1024}]
        def raise_for_status(self):
            pass

    def fake_get(u, *a, **k):
        seen.append(u)
        return FakeResp()

    monkeypatch.setattr(sources.requests, "get", fake_get)
    found = sources.lookup(sources.parse("https://huggingface.co/datasets/owner/pack"))
    assert seen and seen[0].startswith("https://huggingface.co/api/datasets/owner/pack/tree/main")
    assert found["source"] == "hf"
    assert found["files"][0]["url"] == "https://huggingface.co/datasets/owner/pack/resolve/main/dir/cool%20model.safetensors"


def test_batches_import_zip_rejects_bad_assets_and_enforces_size_cap(workspace, monkeypatch):
    import zipfile
    from studio import batches

    bad_zip = workspace / "bad_assets.zip"
    with zipfile.ZipFile(bad_zip, "w") as z:
        z.writestr("batch.json", json.dumps({
            "format": batches.FORMAT, "version": batches.VERSION,
            "id": "b_badassets1", "name": "Bad", "assets": {"a_0123456789ab": "not-a-dict"}, "items": []
        }))
    with pytest.raises(batches.BatchError):
        batches.import_zip(bad_zip)

    cap_zip = workspace / "over_cap.zip"
    with zipfile.ZipFile(cap_zip, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("assets/a_0123456789ab.png", b"A" * 4096)
        z.writestr("batch.json", json.dumps({
            "format": batches.FORMAT, "version": batches.VERSION,
            "id": "b_overcap001", "name": "Cap",
            "assets": {"a_0123456789ab": {"file": "assets/a_0123456789ab.png", "name": "a.png", "kind": "image"}},
            "items": []
        }))
    monkeypatch.setattr(batches, "MAX_TOTAL", 1024)
    with pytest.raises(batches.BatchError, match="limit"):
        batches.import_zip(cap_zip)


def test_loras_safe_model_name_and_uninstall_url_lora(workspace):
    assert loras._safe_model_name("../../evil/foo.safetensors") == "foo.safetensors"
    assert loras._safe_model_name("..") == "model.safetensors"

    fname = "url_test_lora.safetensors"
    f = paths.MODELS / "loras" / fname
    f.write_bytes(b"data")
    part = f.with_suffix(f.suffix + ".part")
    part.write_bytes(b"partial")
    orig = loras.catalog()
    try:
        loras._save([{"filename": fname, "nickname": "URL Test", "source_url": "https://example.com/" + fname,
                      "auto_install": True, "enabled": True,
                      "files": [{"id": None, "name": fname, "url": "https://example.com/" + fname,
                                 "family": "any", "role": "main", "install": True}]}])
        skey = f"url:{fname}"
        util.write_json(loras.STATUS, {"items": {skey: {"state": "failed", "error": "boom"}}})
        loras.uninstall(fname)
        assert not f.exists() and not part.exists()
        st = ((util.read_json(loras.STATUS, {}) or {}).get("items") or {}).get(skey) or {}
        assert st.get("state") is None and st.get("error") is None
    finally:
        loras._save(orig)


def test_export_favorites_imports_cleanly_and_handles_edge_cases():
    import importlib.util

    spec = importlib.util.spec_from_file_location("export_favorites", Path(__file__).resolve().parent.parent / "scripts" / "export_favorites.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    md = mod.markdown([{"folder": "clips/1 test", "source": "MMH3/x.mp4", "settings": {"mode": None}, "assets": []}], "2026-01-01")
    assert "clips/1 test" in md
    txt = mod.prompt_text("MMH3/x.mp4", {"prompt": "hello"}, [("references/a.png", "start image"), ("references/a.png", "end image")])
    assert "start image  references/a.png" in txt and "end image  references/a.png" in txt


def test_system_prompts_v3_parity():
    sp = util.image_yaml("system_prompts.yaml")
    assert int(sp["version"]) == 3
    for key in ("t2v_auto", "i2v_auto", "fl2v_auto", "l2v_auto", "r2v_auto"):
        assert "double quotes" in sp["prompts"][key].lower(), f"missing on-screen text rule in {key}"

