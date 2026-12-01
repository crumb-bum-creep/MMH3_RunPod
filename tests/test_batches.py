"""Batch import and queueing (studio/batches.py) and the Batch Planner's parity with Studio."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import io
import json
import shutil
import zipfile
from pathlib import Path

import pytest

from studio import batches, graph, jobs, library, loras, paths, prompting, recipes, util

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "tests" / "fixtures" / "demo.mmh3batch.zip"


class FakeComfy:
    def on_event(self, cb):
        pass


def _demo_doc() -> dict:
    with zipfile.ZipFile(DEMO) as z:
        return json.loads(z.read("batch.json"))


def _zip(tmp_path: Path, doc: dict | None = None, files: dict[str, bytes] | None = None, name="b.zip",
         extra: list[tuple[str, bytes]] | None = None) -> Path:
    """A batch zip: the demo's files and batch.json unless replaced."""
    out = tmp_path / name
    with zipfile.ZipFile(DEMO) as src, zipfile.ZipFile(out, "w") as z:
        doc = doc if doc is not None else json.loads(src.read("batch.json"))
        z.writestr("batch.json", json.dumps(doc))
        for n in src.namelist():
            if n.startswith("assets/") and (files is None or n not in files):
                z.writestr(n, src.read(n))
        for n, data in (files or {}).items():
            if data is not None:
                z.writestr(n, data)
        for n, data in extra or []:
            z.writestr(n, data)
    return out


@pytest.fixture
def fresh(workspace):
    shutil.rmtree(paths.BATCHES, ignore_errors=True)
    shutil.rmtree(paths.INPUT / batches.INPUT_SUB, ignore_errors=True)
    paths.ensure_dirs()
    (paths.DATA / "studio_form.json").unlink(missing_ok=True)
    return workspace


# --------------------------------------------------------------------------- import

def test_import_lays_out_data_files_and_nicknames(fresh):
    r = batches.import_zip(DEMO, "demo.mmh3batch.zip")
    doc = _demo_doc()
    assert r == {"id": doc["id"], "name": "Rainy city demo", "updated": False}
    d = paths.BATCHES / doc["id"]
    assert json.loads((d / "batch.json").read_text()) == doc  # items unchanged
    state = json.loads((d / "state.json").read_text())
    assert set(state["files"]) == set(doc["assets"]) and state["runs"] == []
    for aid, rel in state["files"].items():
        assert rel == f"mmh3/batches/{doc['id']}/{aid}{Path(doc['assets'][aid]['file']).suffix}"
        p = paths.INPUT / rel
        assert hashlib.sha256(p.read_bytes()).hexdigest() == doc["assets"][aid]["sha256"]
    meta = library._asset_meta()
    walk = next(rel for aid, rel in state["files"].items() if doc["assets"][aid]["kind"] == "video")
    assert meta[walk]["nickname"] == "walk_cycle" and meta[walk]["has_audio"] is True
    assert any(a["file"] == walk for a in library.assets())  # shows in References like any upload


def test_reimport_updates_in_place_reuses_files_and_keeps_runs(fresh, tmp_path):
    batches.import_zip(DEMO)
    doc = _demo_doc()
    state = util.read_json(paths.BATCHES / doc["id"] / "state.json")
    state["runs"] = [{"at": "x", "jobs": {"p": ["j"]}, "skipped": {}}]
    util.write_json(paths.BATCHES / doc["id"] / "state.json", state)
    edited = copy.deepcopy(doc)
    edited["name"] = "Rainy city v2"
    r = batches.import_zip(_zip(tmp_path, edited))
    assert r["updated"] and r["name"] == "Rainy city v2"
    st2 = util.read_json(paths.BATCHES / doc["id"] / "state.json")
    assert st2["runs"] == state["runs"] and st2["files"] == state["files"]
    assert batches.listing()["items"][0]["updated"] is True


def test_another_batch_reuses_the_same_files(fresh, tmp_path):
    batches.import_zip(DEMO)
    other = _demo_doc()
    other["id"] = "b_other12345"
    batches.import_zip(_zip(tmp_path, other))
    a = util.read_json(paths.BATCHES / _demo_doc()["id"] / "state.json")["files"]
    b = util.read_json(paths.BATCHES / "b_other12345" / "state.json")["files"]
    assert a == b and not (paths.INPUT / batches.INPUT_SUB / "b_other12345").exists()


@pytest.mark.parametrize("case,msg", [
    ("traversal", "unsafe path"), ("no_json", "no batch.json"), ("format", "not an MMH3 batch"),
    ("version", "newer Batch Planner"), ("missing_asset", "missing from the zip"),
    ("sha", "damaged"), ("not_zip", "isn't a zip"), ("bad_ext", "can't use"),
])
def test_unusable_zips_are_refused_and_leave_nothing(fresh, tmp_path, case, msg):
    doc = _demo_doc()
    aid, a = next((k, v) for k, v in doc["assets"].items() if v["kind"] == "image")
    if case == "traversal":
        z = _zip(tmp_path, extra=[("../evil.txt", b"x")])
    elif case == "no_json":
        z = tmp_path / "b.zip"
        with zipfile.ZipFile(z, "w") as w:
            w.writestr("assets/x.png", b"x")
    elif case == "format":
        z = _zip(tmp_path, {**doc, "format": "something-else"})
    elif case == "version":
        z = _zip(tmp_path, {**doc, "version": 2})
    elif case == "missing_asset":
        z = _zip(tmp_path, files={a["file"]: None})
    elif case == "sha":
        z = _zip(tmp_path, files={a["file"]: b"\x89PNG not the same bytes"})
    elif case == "not_zip":
        z = tmp_path / "b.zip"
        z.write_bytes(b"hello")
    else:
        doc2 = copy.deepcopy(doc)
        doc2["assets"][aid]["file"] = f"assets/{aid}.exe"
        z = _zip(tmp_path, doc2, files={f"assets/{aid}.exe": b"x"})
    with pytest.raises(batches.BatchError, match=msg):
        batches.import_zip(z)
    assert not (paths.BATCHES / doc["id"]).exists()
    assert not any((paths.INPUT / ".uploading").glob("batch-*"))


def test_an_oversized_zip_is_refused_before_extracting(fresh, tmp_path, monkeypatch):
    monkeypatch.setattr(batches, "MAX_TOTAL", 1000)
    with pytest.raises(batches.BatchError, match="over the 4 GB limit"):
        batches.import_zip(DEMO)


def test_inbox_import_moves_the_zip(fresh):
    shutil.copy(DEMO, paths.BATCH_INBOX / "demo.mmh3batch.zip")
    assert [i["name"] for i in batches.listing()["inbox"]] == ["demo.mmh3batch.zip"]
    batches.import_inbox("demo.mmh3batch.zip")
    assert not (paths.BATCH_INBOX / "demo.mmh3batch.zip").exists()
    assert (paths.BATCH_IMPORTED / "demo.mmh3batch.zip").exists()
    with pytest.raises(batches.BatchError):
        batches.import_inbox("../../etc/passwd.zip")


def test_delete_keeps_the_input_files(fresh):
    batches.import_zip(DEMO)
    bid = _demo_doc()["id"]
    files = util.read_json(paths.BATCHES / bid / "state.json")["files"]
    batches.delete(bid)
    assert not (paths.BATCHES / bid).exists()
    assert all((paths.INPUT / rel).exists() for rel in files.values())


# --------------------------------------------------------------------------- item checks

def _import_items(tmp_path, items, assets_from_demo=True):
    doc = _demo_doc()
    doc["items"] = items
    batches.import_zip(_zip(tmp_path, doc))
    return doc


def test_item_problems_flag_only_that_item(fresh, tmp_path):
    doc = _demo_doc()
    img = [k for k, v in doc["assets"].items() if v["kind"] == "image"]
    vid = next(k for k, v in doc["assets"].items() if v["kind"] == "video")
    good = doc["items"][0]
    items = [
        good,
        {**good, "id": "p_empty", "prompt": "  "},
        {**good, "id": "p_noframe", "mode": "i2v", "start_image": None, "end_image": None},
        {**good, "id": "p_ten", "mode": "r2v", "recipe": {"id": None},
         "refs": [{"asset": img[n % len(img)], "kind": "image"} for n in range(10)]},
        {**good, "id": "p_kind", "mode": "r2v", "recipe": {"id": None}, "refs": [{"asset": vid, "kind": "image"}]},
    ]
    _import_items(tmp_path, items)
    c = {i["id"]: i for i in batches.check(doc["id"])["items"]}
    assert c[good["id"]]["can_queue"]
    assert "no prompt" in c["p_empty"]["reasons"][0]
    assert "start frame" in " ".join(c["p_noframe"]["reasons"])
    assert "at most 9 image references" in c["p_ten"]["reasons"]
    assert "is a video, not an image" in " ".join(c["p_kind"]["reasons"])
    r = batches.queue(doc["id"], jobs.Runner(FakeComfy()), {"checkpoint": "stock", "megapixels": 0.7})
    assert list(r["items"]) == [good["id"]] and set(r["skipped"]) == {"p_empty", "p_noframe", "p_ten", "p_kind"}


# --------------------------------------------------------------------------- queueing

def _touch_lora(name):
    p = loras.LORA_DIR / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")


def test_queue_builds_the_jobs_create_would(fresh):
    batches.import_zip(DEMO)
    doc = _demo_doc()
    files = util.read_json(paths.BATCHES / doc["id"] / "state.json")["files"]
    _touch_lora("batch_style.safetensors")
    runner = jobs.Runner(FakeComfy())
    opts = {"checkpoint": "stock", "megapixels": 0.5, "duration": 12,  # duration is ignored: length is the batch's
            "loras": [{"key": "batch_style.safetensors", "file": "batch_style.safetensors", "strength": 0.8}]}
    r = batches.queue(doc["id"], runner, opts)
    t2v, i2v, r2v, parked = doc["items"]
    assert set(r["items"]) == {t2v["id"], i2v["id"], r2v["id"]} and r["skipped"] == {parked["id"]: "disabled"}
    assert r["jobs"] == 1 + 2 + 1  # i2v has count 2
    by = {iid: [runner.jobs[j] for j in ids] for iid, ids in r["items"].items()}
    a = by[t2v["id"]][0]
    assert (a["duration"], a["aspect"], a["megapixels"], a["checkpoint"]) == (5.0, "16:9", 0.5, "stock")
    assert a["prompt"] == t2v["prompt"] and a["prompt_mode"] == "manual" and a["seed"] == 12345
    assert a["recipe_id"] == "fast" and a["recipe"]["steps"] == 6
    assert a["loras"][0]["file"] == "batch_style.safetensors" and a["loras"][0]["strength"] == 0.8
    assert a["batch"] == {"id": doc["id"], "item": t2v["id"], "name": "Rainy city demo"}
    b1, b2 = by[i2v["id"]]
    assert b1["prompt"] == "" and b1["prompt_mode"] == "auto" and b1["idea"] == i2v["idea"]  # drafted by the pod
    assert b1["start_image"] == files[i2v["start_image"]] and b1["end_image"] == files[i2v["end_image"]]
    assert b1["group"] and b1["group"] == b2["group"] and b1["seed"] != b2["seed"]
    c = by[r2v["id"]][0]
    assert [x["file"] for x in c["refs"]] == [files[x["asset"]] for x in r2v["refs"]]
    assert c["refs"][2]["use_soundtrack"] is True and c["recipe_id"] == "inline"
    assert c["recipe_inline"]["lora"] == "ref2v_turbo_8step"
    order = sorted(runner.jobs.values(), key=lambda j: j["created"])
    assert [j["batch"]["item"] for j in order] == [t2v["id"], i2v["id"], i2v["id"], r2v["id"]]
    st = util.read_json(paths.BATCHES / doc["id"] / "state.json")
    assert st["runs"][-1]["jobs"] == r["items"] and st["last_options"]["megapixels"] == 0.5
    assert "duration" not in st["last_options"]
    assert batches.defaults(st)["megapixels"] == 0.5  # offered next time


def test_aspect_override_and_group_by_mode(fresh):
    batches.import_zip(DEMO)
    doc = _demo_doc()
    runner = jobs.Runner(FakeComfy())
    chk = batches.check(doc["id"], {"checkpoint": "stock", "aspect": "1:1"})
    t2v = next(i for i in chk["items"] if i["id"] == doc["items"][0]["id"])
    assert "drafted for 16:9, queued at 1:1" in t2v["warnings"]
    r = batches.queue(doc["id"], runner, {"checkpoint": "stock", "aspect": "1:1", "group": True,
                                          "items": [doc["items"][2]["id"], doc["items"][0]["id"], doc["items"][1]["id"]]})
    order = sorted(runner.jobs.values(), key=lambda j: j["created"])
    assert all(j["aspect"] == "1:1" for j in order)
    assert [j["mode"] for j in order] == ["t2v", "i2v", "i2v", "r2v"]  # batch order, families grouped
    assert r["jobs"] == 4


def test_defaults_come_from_create(fresh):
    util.write_json(paths.DATA / "studio_form.json", {"checkpoint": "stock", "megapixels": 0.9,
                                                      "loras": [{"key": "k", "strength": 1}]})
    batches.import_zip(DEMO)
    d = batches.detail(_demo_doc()["id"])["defaults"]
    assert (d["checkpoint"], d["megapixels"], d["loras"][0]["key"]) == ("stock", 0.9, "k")


def test_lora_without_a_file_for_a_family_is_skipped_with_a_note(fresh, tmp_path, monkeypatch):
    batches.import_zip(DEMO)
    doc = _demo_doc()
    _touch_lora("only_t2v.safetensors")
    util.write_yaml(loras.CATALOG, {"loras": [{"version_id": 4242, "nickname": "T2V only", "files": [
        {"id": 1, "name": "only_t2v.safetensors", "family": "fl2v", "role": "main", "install": True}]}]})
    runner = jobs.Runner(FakeComfy())
    r = batches.queue(doc["id"], runner, {"checkpoint": "stock", "loras": [{"key": "4242", "strength": 1}]})
    assert any("T2V only skipped" in n and "R2V" in n for n in r["notes"])
    jobs_by_mode = {j["mode"]: j for j in runner.jobs.values()}
    assert jobs_by_mode["t2v"]["loras"] and not jobs_by_mode["r2v"]["loras"]
    util.write_yaml(loras.CATALOG, {"loras": []})


def test_checkpoint_without_a_model_for_a_family(fresh, monkeypatch):
    batches.import_zip(DEMO)
    real = loras.checkpoint_file
    monkeypatch.setattr(loras, "checkpoint_file", lambda ck, fam: None if (ck, fam) == ("r2v_only", "fl2v")
                        else real("stock", fam))
    c = {i["id"]: i for i in batches.check(_demo_doc()["id"], {"checkpoint": "r2v_only"})["items"]}
    t2v = _demo_doc()["items"][0]["id"]
    assert not c[t2v]["can_queue"] and "has no T2V/I2V model" in c[t2v]["reasons"][0]


@pytest.mark.parametrize("rule", ["compare", "pod_override", "default_av", "tuned", "inline", "missing"])
def test_recipe_rules(fresh, tmp_path, rule):
    doc = _demo_doc()
    t2v, _, r2v, _ = doc["items"]
    item = copy.deepcopy(r2v if rule in ("default_av", "missing", "inline") else t2v)
    item["id"] = "p_rule"
    if rule == "compare":
        item["compare"] = True
    if rule == "default_av":
        item["recipe"] = {"id": None, "family": "ref2v", "label": "Pod default", "values": None, "overrides": {}}
    if rule == "missing":
        item["recipe"] = {"id": "my_steady", "family": "ref2v", "label": "My steady", "values": None, "overrides": {}}
    doc["items"] = [item]
    batches.import_zip(_zip(tmp_path, doc))
    runner = jobs.Runner(FakeComfy())
    opts = {"checkpoint": "stock", "recipe": {"fl2v": "upstream"}} if rule == "pod_override" else {"checkpoint": "stock"}
    r = batches.queue(doc["id"], runner, opts)
    if rule == "missing":
        assert r["jobs"] == 0 and "isn't on this pod" in r["skipped"]["p_rule"]
        return
    js = [runner.jobs[j] for j in r["items"]["p_rule"]]
    if rule == "compare":
        assert len(js) == len(recipes.catalog()["fl2v"]["compare"]) and len({j["seed"] for j in js}) == 1
    elif rule == "pod_override":
        assert js[0]["recipe_id"] == "upstream" and js[0]["overrides"] == {}
    elif rule == "default_av":
        assert js[0]["recipe_id"] == recipes.catalog()["ref2v"]["av_recipe"]
    elif rule == "tuned":
        assert js[0]["recipe_id"] == "fast" and js[0]["overrides"] == {"steps": 6}
    elif rule == "inline":
        assert js[0]["recipe_id"] == "inline" and js[0]["recipe"]["label"] == "Custom"
        again = runner.retry(js[0]["id"])[0]  # Retry rebuilds the inline recipe
        assert again["recipe_id"] == "inline" and again["recipe"] == js[0]["recipe"]
        rec = library.normalize_record(runner._record(js[0], {}, 0.0))
        assert rec["recipe_id"] is None and rec["overrides"]["steps"] == 8  # Reuse: default, tuned the same


def test_inline_recipes_validate_like_any_recipe():
    with pytest.raises(recipes.RecipeError):
        recipes.inline("t2v", {"lora": "ref2v_turbo_8step", "steps": 8})  # an R2V LoRA on T2V
    r = recipes.inline("r2v", {"lora": "none", "steps": 4, "shift": "off", "extend": "off"}, "Bare")
    assert r["lora"] is None and "shift" not in r and r["id"] == "inline" and r["label"] == "Bare"


def test_the_record_carries_the_batch(fresh):
    batches.import_zip(DEMO)
    runner = jobs.Runner(FakeComfy())
    r = batches.queue(_demo_doc()["id"], runner, {"checkpoint": "stock"})
    job = runner.jobs[r["items"][_demo_doc()["items"][0]["id"]][0]]
    assert runner._record(job, {}, 0.0)["batch"]["name"] == "Rainy city demo"


# --------------------------------------------------------------------------- planner parity

@pytest.fixture(scope="module")
def planner():
    spec = importlib.util.spec_from_file_location("batch_planner", ROOT / "scripts" / "batch_planner.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_planner_carries_studios_config(planner):
    sp = util.image_yaml("system_prompts.yaml")
    assert planner.PROMPTS == sp["prompts"] and planner.SYSTEM_PROMPTS_VERSION == int(sp["version"])
    assert planner.RECIPES == util.image_yaml("recipes.yaml")["families"]
    models = util.image_yaml("models.yaml")["models"]
    assert planner.TURBO == {mid: {"label": m.get("label") or mid, "file": m["file"], "used_by": m.get("used_by") or []}
                             for mid, m in models.items() if m.get("role") == "turbo"}
    assert set(planner.ASPECTS) == set(graph.ASPECTS) and planner.MAX_REFS == graph.MAX_REFS


def test_planner_formats_prompts_like_studio(planner):
    jobs_ = [
        {"mode": "t2v", "aspect": "16:9", "megapixels": 0.7, "duration": 5},
        {"mode": "i2v", "aspect": "9:16", "megapixels": 0.7, "duration": 7.5, "start_image": "a", "end_image": None},
        {"mode": "i2v", "aspect": "9:16", "megapixels": 0.85, "duration": 4, "start_image": "a", "end_image": "b"},
        {"mode": "i2v", "aspect": "2:3", "megapixels": 0.7, "duration": 12, "start_image": None, "end_image": "b"},
    ]
    body = "integrated_multimodal_description: [Shot 1] x [Shot 2] y\n\noverall_soundscape: z"
    for j in jobs_:
        assert planner.format_block(j) == prompting.format_block(j)
        assert planner.align_keyframes(j, body) == prompting.align_keyframes(j, body)
    for s in (1, 2.5, 5, 7.5, 15):
        assert planner.frame_count(s) == graph.frame_count(s)
    for a in graph.ASPECTS:
        for mp in (0.25, 0.7, 1.2):
            assert tuple(planner.resolution(a, mp)) == tuple(graph.resolution(a, mp))
    refs = [{"kind": "image"}, {"kind": "video", "use_soundtrack": True}, {"kind": "audio"}, {"kind": "image"},
            {"kind": "video", "use_soundtrack": False}]
    assert planner.reference_tags(refs) == graph.reference_tags(refs)


def test_planner_recipe_snapshots_match_resolve(planner):
    strip = ("id", "family", "overridden", "label", "note")
    for fam, spec in util.image_yaml("recipes.yaml")["families"].items():
        mode = recipes.MODE_OF_FAMILY[fam]
        for rid in spec["recipes"]:
            for ov in ({}, {"steps": 6}, {"shift": "off", "strength": 0.7}, {"extend": "off", "sampler": "dpmpp_2m"}):
                got = planner.normalize_recipe({"id": rid, "family": fam, "overrides": ov}, fam)["values"]
                want = {k: v for k, v in recipes.resolve(mode, rid, ov).items() if k not in strip}
                assert got == want, (fam, rid, ov)
