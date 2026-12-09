"""The CI/CD files are plain text that only run on GitHub, so these tests guard what can be checked here."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def load(name):
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def triggers(workflow):
    return workflow.get("on") or workflow.get(True)       # YAML turns the key `on` into True


def steps_text(job):
    return "\n".join(str(step.get("run", "")) + str(step.get("uses", "")) for step in job["steps"])


def test_ci_runs_the_tests_on_every_push_and_pull_request():
    ci = load("ci.yml")
    assert "pull_request" in triggers(ci) and "push" in triggers(ci)
    text = steps_text(ci["jobs"]["tests"])
    assert "pytest" in text and "-r requirements.txt" in text
    assert "https://download.pytorch.org/whl/cpu" in text          # CPU PyTorch, not the multi-gigabyte CUDA build
    assert "python-version" in str(ci["jobs"]["tests"]["steps"]) and "3.12" in str(ci["jobs"]["tests"]["steps"])


def test_ci_pins_the_same_torch_as_the_project():
    pinned = (ROOT / "requirements-model.txt").read_text()
    text = steps_text(load("ci.yml")["jobs"]["tests"])
    for package in ("torch==2.15.0", "torchvision==0.29.2"):
        assert package in pinned and package in text


def test_secret_scan_reads_the_whole_history():
    job = load("ci.yml")["jobs"]["secrets"]
    assert any(step.get("with", {}).get("fetch-depth") == 0 for step in job["steps"])
    assert "gitleaks" in steps_text(job)


def test_docker_workflow_builds_both_images_that_exist():
    docker = load("docker.yml")
    matrix = docker["jobs"]["build"]["strategy"]["matrix"]["include"]
    assert {m["service"] for m in matrix} == {"api", "dashboard"}
    for entry in matrix:
        assert (ROOT / entry["dockerfile"]).is_file()
    text = steps_text(docker["jobs"]["build"])
    assert "/health" in text and "/_stcore/health" in text and "roadsign_" in text


def test_docker_workflow_validates_every_monitoring_file_it_names():
    text = steps_text(load("docker.yml")["jobs"]["validate"])
    for name in ("prometheus.yml", "alerts.yml", "alertmanager.yml"):
        assert name in text and (ROOT / "docker" / "monitoring" / name).is_file()
    assert "--profile monitoring --profile mlops config" in text


def test_images_are_only_published_for_version_tags_and_with_the_minimum_rights():
    job = load("docker.yml")["jobs"]["publish"]
    assert job["if"] == "startsWith(github.ref, 'refs/tags/v')"
    assert job["permissions"] == {"contents": "read", "packages": "write"}
    assert load("docker.yml")["permissions"] == {"contents": "read"}


def test_workflows_never_contain_a_literal_secret():
    for path in WORKFLOWS.glob("*.yml"):
        text = path.read_text(encoding="utf-8")
        for line in text.splitlines():
            if "secrets." in line:
                assert "secrets.GITHUB_TOKEN" in line, f"{path.name}: {line.strip()}"


def test_helper_scripts_exist_and_never_delete_volumes():
    for name in ("start_all.ps1", "stop_all.ps1"):
        text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert "docker compose" in text and " -v" not in text.replace("-version", "")
    assert "healthy" in (ROOT / "scripts" / "start_all.ps1").read_text(encoding="utf-8")


def test_dependabot_is_valid():
    config = yaml.safe_load((ROOT / ".github" / "dependabot.yml").read_text())
    assert {u["package-ecosystem"] for u in config["updates"]} == {"github-actions", "docker"}


def test_the_scripts_start_and_stop_the_pipeline_worker_and_the_autostart_is_optional():
    start = (ROOT / "scripts" / "start_all.ps1").read_text(encoding="utf-8")
    stop = (ROOT / "scripts" / "stop_all.ps1").read_text(encoding="utf-8")
    assert "src.orchestration.worker start" in start and "-NoPipeline" in start and "-WaitForDocker" in start
    assert "src.orchestration.worker stop" in stop
    install = (ROOT / "scripts" / "install_autostart.ps1").read_text(encoding="utf-8")
    assert "Register-ScheduledTask" in install and "-WaitForDocker" in install and "RoadSignMLOps" in install
    assert "Unregister-ScheduledTask" in (ROOT / "scripts" / "uninstall_autostart.ps1").read_text(encoding="utf-8")


def test_env_example_has_only_empty_secrets_and_the_weekly_backup_script_exists():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    for line in (root / ".env.example").read_text(encoding="utf-8").splitlines():
        if line.startswith(("ROBOFLOW_API_KEY", "KAGGLE_KEY", "KAGGLE_USERNAME", "ROAD_SIGN_API_KEY")):
            assert line.split("=", 1)[1].strip() == "", f"a secret value in .env.example: {line.split('=')[0]}"
    text = (root / "scripts" / "schedule_backup.ps1").read_text(encoding="utf-8")
    assert "RoadSignBackup" in text and "-Remove" in text and "backup.ps1" in text
    assert "preload" in (root / "configs" / "serving_docker.yaml").read_text(encoding="utf-8")
