import ast
import json
import sqlite3
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.orchestration import dashboards, kaggle_runner as kr, pipeline as pl

PROFILE = {"seeds": [42, 43], "detector_epochs": 2, "classifier_epochs": 3, "fraction": 0.5}


# ----------------------------------------------------------------------- packaging
def make_tree(root: Path):
    for rel, text in {"src/a.py": "x = 1\n", "src/sub/b.py": "y = 2\n", "configs/c.yaml": "k: 1\n", "pytest.ini": "[pytest]\n",
                      "data/processed/yolo/data.yaml": "names: {}\n", "data/processed/crops/x.png": "png",
                      "data/processed/crops.csv": "file\n", "data/processed/processed_images.csv": "image_id\n",
                      "data/splits/split_summary.json": "{}", "src/__pycache__/junk.pyc": "junk"}.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def test_checksum_changes_with_content_and_ignores_caches(tmp_path):
    make_tree(tmp_path)
    first = kr.checksum(tmp_path, kr.CODE_ITEMS)
    (tmp_path / "src" / "__pycache__" / "junk.pyc").write_text("other", encoding="utf-8")
    assert kr.checksum(tmp_path, kr.CODE_ITEMS) == first
    (tmp_path / "src" / "a.py").write_text("x = 2\n", encoding="utf-8")
    assert kr.checksum(tmp_path, kr.CODE_ITEMS) != first


def test_packages_contain_the_expected_files_and_no_caches(tmp_path):
    make_tree(tmp_path)
    work = tmp_path / "work"
    code, data = kr.package_code(work, tmp_path), kr.package_data(work, tmp_path)
    names = zipfile.ZipFile(code["folder"] / "code.zip").namelist()
    assert "src/a.py" in names and "configs/c.yaml" in names and not any("pycache" in n for n in names)
    assert "data/processed/crops/x.png" in zipfile.ZipFile(data["folder"] / "data.zip").namelist()
    assert (code["folder"] / "CHECKSUM.txt").read_text(encoding="utf-8") == code["sha256"]


def test_packaging_refuses_when_data_is_missing(tmp_path):
    with pytest.raises(kr.KaggleError, match="missing"):
        kr.package_data(tmp_path / "work", tmp_path)


# ----------------------------------------------------------------------- upload only when changed
class FakeApi:
    def __init__(self, existing=False, statuses=("ready",)):
        self.existing, self.statuses, self.calls = existing, list(statuses), []

    def dataset_status(self, ref):
        if not self.existing:
            raise ValueError("not found")
        return self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]

    def dataset_create_new(self, folder, **kw):
        self.calls.append("create")
        self.existing = True

    def dataset_create_version(self, folder, version_notes, **kw):
        self.calls.append("version")


def test_dataset_is_created_then_skipped_then_versioned_when_the_checksum_changes(tmp_path):
    make_tree(tmp_path)
    work, api = tmp_path / "work", FakeApi()
    package = kr.package_code(work, tmp_path)
    assert kr.ensure_dataset(api, "me", "code", "code", package, work, sleep=lambda s: None) == "created"
    meta = json.loads((package["folder"] / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "me/code" and meta["isPrivate"] is True
    assert kr.ensure_dataset(api, "me", "code", "code", package, work, sleep=lambda s: None) == "unchanged"
    assert api.calls == ["create"]
    (tmp_path / "src" / "a.py").write_text("x = 3\n", encoding="utf-8")
    changed = kr.package_code(work, tmp_path)
    assert kr.ensure_dataset(api, "me", "code", "code", changed, work, sleep=lambda s: None) == "new version"
    assert api.calls == ["create", "version"]


def test_upload_state_is_not_trusted_when_the_dataset_was_deleted_on_kaggle(tmp_path):
    make_tree(tmp_path)
    work = tmp_path / "work"
    package = kr.package_code(work, tmp_path)
    kr.ensure_dataset(FakeApi(), "me", "code", "code", package, work, sleep=lambda s: None)
    gone = FakeApi(existing=False)
    assert kr.ensure_dataset(gone, "me", "code", "code", package, work, sleep=lambda s: None) == "created"


def test_upload_waits_until_ready_and_gives_up_after_the_limit(tmp_path):
    make_tree(tmp_path)
    work = tmp_path / "work"
    package = kr.package_code(work, tmp_path)
    slow = FakeApi(existing=True, statuses=("pending", "pending", "ready"))
    kr.ensure_dataset(slow, "me", "code", "code", package, work, poll_seconds=0, sleep=lambda s: None)
    never = FakeApi(existing=True, statuses=("pending",))
    with pytest.raises(kr.KaggleError, match="not ready"):
        kr.ensure_dataset(never, "me", "other", "other", package, work, wait_minutes=0, sleep=lambda s: None)


# ----------------------------------------------------------------------- jobs and kernel
def test_jobs_cover_both_architectures_for_every_seed():
    jobs = kr.build_jobs(PROFILE, {})
    assert [j["name"] for j in jobs] == [
        "arch1_yolo26s_2class_seed42", "arch2_yolo26s_1class_seed42", "arch2_convnext_tiny_seed42",
        "arch1_yolo26s_2class_seed43", "arch2_yolo26s_1class_seed43", "arch2_convnext_tiny_seed43"]
    assert jobs[0]["epochs"] == 2 and jobs[2]["epochs"] == 3 and jobs[0]["arch"] == 1 and jobs[1]["arch"] == 2


def test_kernel_folder_has_valid_metadata_and_a_script_that_carries_the_jobs(tmp_path):
    kcfg = {"kernel": "road-sign-training", "code_dataset": "code", "data_dataset": "data"}
    jobs = kr.build_jobs(PROFILE, {})
    folder = kr.write_kernel_folder(tmp_path, "me", kcfg, jobs, {"git_commit": "abc", "git_dirty": "False"})
    meta = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "me/road-sign-training" and meta["enable_gpu"] and meta["enable_internet"] and meta["is_private"]
    assert meta["dataset_sources"] == ["me/code", "me/data"] and meta["title"] == "road sign training"
    script = (folder / "run_kernel.py").read_text(encoding="utf-8")
    ast.parse(script)
    assert "__JOBS__" not in script and "arch2_convnext_tiny_seed43" in script


def load_kernel(tmp_path, monkeypatch):
    template = Path(kr.__file__).with_name("kaggle_kernel.py").read_text(encoding="utf-8").replace("__JOBS__", '{"jobs": [], "git": {}}')
    monkeypatch.setenv("KERNEL_INPUT", str(tmp_path / "input"))
    monkeypatch.setenv("KERNEL_WORKING", str(tmp_path / "work"))
    namespace = {"__name__": "kernel_under_test"}
    exec(compile(template, "kernel", "exec"), namespace)
    return namespace


def make_data_tree(base: Path):
    (base / "processed" / "yolo").mkdir(parents=True)
    (base / "processed" / "yolo" / "data.yaml").write_text("names: {}\n", encoding="utf-8")
    (base / "splits").mkdir()
    (base / "splits" / "split_summary.json").write_text("{}", encoding="utf-8")


@pytest.mark.parametrize("layout", ["zip", "extracted_into_folder_named_data", "extracted_flat"])
def test_kernel_finds_the_data_however_kaggle_presents_the_dataset(tmp_path, monkeypatch, layout):
    ns = load_kernel(tmp_path, monkeypatch)
    dataset = tmp_path / "input" / "road-sign-data"
    dataset.mkdir(parents=True)
    if layout == "zip":
        make_data_tree(tmp_path / "stage" / "data")
        with zipfile.ZipFile(dataset / "data.zip", "w") as zf:
            for p in (tmp_path / "stage").rglob("*"):
                if p.is_file():
                    zf.write(p, p.relative_to(tmp_path / "stage").as_posix())
    elif layout == "extracted_into_folder_named_data":          # what Kaggle did: data/data/processed
        make_data_tree(dataset / "data" / "data")
    else:
        make_data_tree(dataset)
    project = tmp_path / "project"
    project.mkdir()
    ns["unpack_data"](project)
    assert (project / "data" / "processed" / "yolo" / "data.yaml").is_file()
    assert (project / "data" / "splits" / "split_summary.json").is_file()


def test_kernel_stops_at_once_when_the_data_is_missing(tmp_path, monkeypatch):
    ns = load_kernel(tmp_path, monkeypatch)
    (tmp_path / "input" / "other").mkdir(parents=True)
    with pytest.raises(SystemExit, match="not found"):
        ns["unpack_data"](tmp_path)


def test_kernel_script_unpacks_the_code_from_a_zip_or_an_extracted_dataset(tmp_path, monkeypatch):
    ns = load_kernel(tmp_path, monkeypatch)
    inputs = tmp_path / "input"
    (inputs / "ds1").mkdir(parents=True)
    with zipfile.ZipFile(inputs / "ds1" / "code.zip", "w") as zf:
        zf.writestr("src/x.py", "1")
    target = tmp_path / "project"
    target.mkdir()
    ns["unpack"]("code.zip", ["src", "configs"], target)
    assert (target / "src" / "x.py").is_file()
    with pytest.raises(SystemExit):
        ns["unpack"]("nothing.zip", ["nothing"], target)


# ----------------------------------------------------------------------- waiting, downloading
def status_response(name, message=""):
    return SimpleNamespace(status=SimpleNamespace(name=name), failure_message=message)


class FakeKernelApi:
    def __init__(self, names):
        self.names = list(names)
        self.pushed = None
        self.pages = [(["a.txt"], "t1"), (["b.txt"], "")]

    def kernels_status(self, ref):
        return status_response(self.names.pop(0) if len(self.names) > 1 else self.names[0])

    def kernels_push(self, folder, **kw):
        self.pushed = (folder, kw)
        return SimpleNamespace(error=None)

    def kernels_output(self, ref, path, **kw):
        return self.pages.pop(0)


def test_wait_for_kernel_returns_on_complete_and_raises_on_error_or_timeout():
    quiet = lambda *a, **k: None                                             # noqa: E731
    assert kr.wait_for_kernel(FakeKernelApi(["QUEUED", "RUNNING", "COMPLETE"]), "me/k", 1, 0, sleep=quiet, log=quiet) == "complete"
    with pytest.raises(kr.KaggleError, match="error"):
        kr.wait_for_kernel(FakeKernelApi(["RUNNING", "ERROR"]), "me/k", 1, 0, sleep=quiet, log=quiet)
    with pytest.raises(kr.KaggleError, match="did not finish"):
        kr.wait_for_kernel(FakeKernelApi(["RUNNING"]), "me/k", 0, 0, sleep=quiet, log=quiet)


def test_push_passes_the_accelerator_and_reports_refusals(tmp_path):
    api = FakeKernelApi(["COMPLETE"])
    kr.push_kernel(api, tmp_path, "NvidiaTeslaT4")
    assert api.pushed[1] == {"acc": "NvidiaTeslaT4"}
    refusing = SimpleNamespace(kernels_push=lambda folder, **kw: SimpleNamespace(error="bad slug"))
    with pytest.raises(kr.KaggleError, match="bad slug"):
        kr.push_kernel(refusing, tmp_path)


def test_download_follows_every_page_of_the_output(tmp_path):
    assert kr.download_outputs(FakeKernelApi(["COMPLETE"]), "me/k", tmp_path / "out") == ["a.txt", "b.txt"]


def test_relocate_store_rewrites_both_kinds_of_location(tmp_path):
    db = tmp_path / "m.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE runs (artifact_uri TEXT)")
    con.execute("CREATE TABLE experiments (artifact_location TEXT)")
    con.executemany("INSERT INTO runs VALUES (?)", [("file:///kaggle/working/outputs/mlruns/1/r/artifacts",), ("/kaggle/working/outputs/x",), ("s3://other/y",)])
    con.execute("INSERT INTO experiments VALUES ('/kaggle/working/outputs/mlruns/1')")
    con.commit()
    con.close()
    new_root = tmp_path / "outputs"
    new_root.mkdir()
    assert kr.relocate_store(db, "/kaggle/working/outputs", new_root) == 3
    con = sqlite3.connect(db)
    uris = [r[0] for r in con.execute("SELECT artifact_uri FROM runs")]
    assert uris[0] == new_root.resolve().as_uri() + "/mlruns/1/r/artifacts" and uris[1] == new_root.resolve().as_uri() + "/x"
    assert uris[2] == "s3://other/y"


def test_check_jobs_reports_missing_and_failed_jobs(tmp_path):
    jobs = [{"name": "a"}, {"name": "b"}, {"name": "c"}]
    with pytest.raises(kr.KaggleError, match="did not get as far"):
        kr.check_jobs(tmp_path, jobs)
    (tmp_path / "jobs_status.json").write_text(json.dumps({"jobs": [{"name": "a", "ok": True}, {"name": "b", "ok": False}]}), encoding="utf-8")
    with pytest.raises(kr.KaggleError) as error:
        kr.check_jobs(tmp_path, jobs)
    assert "b: failed" in str(error.value) and "c: not run" in str(error.value)
    (tmp_path / "jobs_status.json").write_text(json.dumps({"jobs": [{"name": n, "ok": True} for n in "abc"]}), encoding="utf-8")
    assert len(kr.check_jobs(tmp_path, jobs)["jobs"]) == 3


def test_credentials_are_checked_before_anything_is_uploaded(monkeypatch):
    for key in ("KAGGLE_USERNAME", "KAGGLE_API_TOKEN", "KAGGLE_KEY"):
        monkeypatch.delenv(key, raising=False)
    assert "KAGGLE_USERNAME" in kr.credentials_problem()
    monkeypatch.setenv("KAGGLE_USERNAME", "me")
    assert "KAGGLE_API_TOKEN" in kr.credentials_problem()
    monkeypatch.setenv("KAGGLE_API_TOKEN", "secret")
    assert kr.credentials_problem() is None
    monkeypatch.delenv("KAGGLE_USERNAME")
    with pytest.raises(kr.KaggleError):
        kr.get_api()


# ----------------------------------------------------------------------- pipeline helpers and dashboards
def test_summary_averages_seeds_and_skips_missing_reports(tmp_path):
    def report(recall):
        return {"metrics": {"positive": {"recall": recall, "precision": 0.5, "ap50": 0.4},
                            "class_agnostic": {"recall": 0.9}, "classification_of_found": {"accuracy": 0.8}}}
    for seed, recall in ((1, 0.6), (2, 0.8)):
        (tmp_path / f"evaluation_arch1_val_t_seed{seed}.json").write_text(json.dumps(report(recall)), encoding="utf-8")
    summary = pl.summarise("t", [1, 2, 3], tmp_path, None)
    assert summary["architectures"]["1"]["recall"] == {"mean": 0.7, "std": 0.1414}
    assert summary["architectures"]["1"]["seeds_done"] == [1, 2]
    assert summary["architectures"]["2"]["recall"] == {"mean": None, "std": None}
    text = pl.summary_markdown(summary, "Non-Reflective")
    assert "0.7 ± 0.1414" in text and "| 2: YOLO26s + ConvNeXt-Tiny | 0 |" in text


def test_dashboard_commands_use_the_configured_ports_and_the_project_store():
    c = dashboards.commands("python")
    assert "mlflow" in c["mlflow"] and "ui" in c["mlflow"] and "5000" in c["mlflow"]
    assert any(a.startswith("sqlite:///") for a in c["mlflow"])
    assert c["prefect"][-6:] == ["server", "start", "--host", "127.0.0.1", "--port", "4200"]


def test_dashboards_report_not_running_when_nothing_listens(monkeypatch):
    monkeypatch.setattr(dashboards, "ports", lambda: {"mlflow_port": 59998, "prefect_port": 59999})
    assert not dashboards.mlflow_up() and not dashboards.prefect_server_up()


def test_packaging_does_not_need_pytest_ini_and_includes_it_when_present(tmp_path):
    make_tree(tmp_path)
    (tmp_path / "pytest.ini").unlink()
    code = kr.package_code(tmp_path / "work", tmp_path)
    assert "pytest.ini" not in zipfile.ZipFile(code["folder"] / "code.zip").namelist()
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    assert "pytest.ini" in zipfile.ZipFile(kr.package_code(tmp_path / "work", tmp_path)["folder"] / "code.zip").namelist()


def test_deliberate_kaggle_errors_are_not_retried():
    prefect = pytest.importorskip("prefect")
    from src.orchestration import flow
    failed = lambda exc: SimpleNamespace(result=lambda raise_on_failure=True: exc)          # noqa: E731
    assert flow.retry_only_unexpected_errors(None, None, failed(kr.KaggleError("bad"))) is False
    assert flow.retry_only_unexpected_errors(None, None, failed(ConnectionError("network"))) is True


def test_download_reports_progress_page_by_page(tmp_path):
    messages = []
    kr.download_outputs(FakeKernelApi(["COMPLETE"]), "me/k", tmp_path / "out", log=messages.append)
    assert len(messages) == 2 and "page 2" in messages[1] and "2 files" in messages[1]


def test_resume_downloads_a_finished_kernel_and_refuses_an_unfinished_one(tmp_path):
    mcfg = {"orchestration": {"kaggle": {"kernel": "k"}}}
    done = pl.download_finished_kernel(FakeKernelApi(["COMPLETE"]), "me", mcfg, tmp_path / "o", log=lambda m: None)
    assert done == {"kernel": "me/k", "downloaded_files": 2, "resumed": True}
    with pytest.raises(kr.KaggleError, match="cannot resume"):
        pl.download_finished_kernel(FakeKernelApi(["RUNNING"]), "me", mcfg, tmp_path / "o", log=lambda m: None)


def test_outputs_are_found_whether_or_not_kaggle_nested_them(tmp_path):
    flat = tmp_path / "flat"
    flat.mkdir()
    (flat / "jobs_status.json").write_text("{}", encoding="utf-8")
    assert pl.resolve_outputs(flat) == flat
    nested = tmp_path / "nested"                       # what Kaggle returns: its whole working folder
    (nested / "outputs" / "runs").mkdir(parents=True)
    (nested / "project" / "data" / "outputs").mkdir(parents=True)
    (nested / "outputs" / "jobs_status.json").write_text("{}", encoding="utf-8")
    assert pl.resolve_outputs(nested) == nested / "outputs"
    assert pl.resolve_outputs(tmp_path / "missing") == tmp_path / "missing"


def test_a_kernel_still_active_on_kaggle_stops_the_run_before_anything_is_pushed(tmp_path):
    make_tree(tmp_path)
    api = FakeKernelApi(["RUNNING"])
    api.dataset_status = lambda ref: "ready"
    mcfg = {"orchestration": {"kaggle": {"code_dataset": "c", "data_dataset": "d", "kernel": "k", "upload_wait_minutes": 0,
                                         "poll_seconds": 0, "timeout_hours": 1, "accelerator": ""}}}
    import src.orchestration.pipeline as pipeline
    original = (kr.package_code, kr.package_data, kr.ensure_dataset)
    kr.package_code = kr.package_data = lambda work: {"folder": work, "sha256": "x", "bytes": 1}
    kr.ensure_dataset = lambda *a, **k: "unchanged"
    try:
        with pytest.raises(kr.KaggleError, match="still running"):
            pipeline.upload_and_train(api, "me", mcfg, [], tmp_path / "w", tmp_path / "o", log=lambda m: None)
    finally:
        kr.package_code, kr.package_data, kr.ensure_dataset = original
    assert api.pushed is None


def test_the_session_limit_error_tells_the_person_what_to_do(tmp_path):
    refusing = SimpleNamespace(kernels_push=lambda folder, **kw: SimpleNamespace(error="Maximum batch GPU session count of 2 reached."))
    with pytest.raises(kr.KaggleError, match="View Active Events"):
        kr.push_kernel(refusing, tmp_path)
