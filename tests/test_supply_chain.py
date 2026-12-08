from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import yaml

from memo.cli import _load_all_commands, cli
from memo.surface import mcp_profile_token_cost

_load_all_commands()  # the root group resolves lazily; materialize for inventory

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def _workflow_configs() -> list[tuple[Path, dict[str, object]]]:
    return [
        (path, yaml.safe_load(path.read_text(encoding="utf-8")))
        for path in sorted(WORKFLOWS.glob("*.yml"))
    ]


def test_dependabot_covers_every_shipped_dependency_surface() -> None:
    config = yaml.safe_load((ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8"))

    assert config["version"] == 2
    updates = config["updates"]
    assert {entry["package-ecosystem"] for entry in updates} == {
        "docker",
        "github-actions",
        "npm",
        "uv",
    }
    assert {(entry["package-ecosystem"], entry["directory"]) for entry in updates} == {
        ("docker", "/"),
        ("github-actions", "/"),
        ("npm", "/editors/vscode"),
        ("npm", "/web-chat"),
        ("uv", "/"),
    }
    assert all(entry["schedule"]["interval"] == "weekly" for entry in updates)


def test_mlx_lm_floor_replaces_the_transformers_cap() -> None:
    """mlx-lm <0.32 calls AutoTokenizer.register(str), which transformers >=5.13
    rejects at import. The floor on mlx-lm is the guard; re-adding a cap on
    transformers or mlx-vlm would silently pin the stack to stale releases."""
    config = yaml.safe_load((ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8"))
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]

    uv_update = next(entry for entry in config["updates"] if entry["package-ecosystem"] == "uv")
    ignored = {entry["dependency-name"] for entry in uv_update.get("ignore", [])}

    assert ignored.isdisjoint({"transformers", "mlx-vlm", "pytest"})
    assert any(dependency.startswith("mlx-lm>=0.32;") for dependency in project["dependencies"])
    assert not any(dependency.startswith("transformers") for dependency in project["dependencies"])
    assert "pytest>=9.0.3,<10" in project["optional-dependencies"]["dev"]


def test_starlette_test_client_uses_the_supported_http_transport() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]

    assert "httpx2>=2.5,<3" in project["optional-dependencies"]["dev"]


def test_dependency_security_workflow_is_frozen_and_enforcing() -> None:
    workflow = (WORKFLOWS / "dependency-security.yml").read_text(encoding="utf-8")

    assert "uv export --frozen" in workflow
    assert "pip-audit==2.10.1" in workflow
    assert "pip-audit --strict" in workflow
    assert "actions/setup-node@949feb2413d6458794dcd2491c4babbbce0c15c1" in workflow
    assert "cache-dependency-path: web-chat/package-lock.json" in workflow
    assert "npm ci" in workflow
    assert "npm audit --audit-level=low" in workflow
    assert "actions/dependency-review-action@bbc44d14a204704ccc493733616cd1e93a0321ec" in workflow
    assert "pull_request:" in workflow
    assert "schedule:" in workflow


def test_web_chat_ci_type_checks_and_builds() -> None:
    workflow = (WORKFLOWS / "test.yml").read_text(encoding="utf-8")

    assert "web-chat:" in workflow
    assert "actions/setup-node@949feb2413d6458794dcd2491c4babbbce0c15c1" in workflow
    assert "cache-dependency-path: web-chat/package-lock.json" in workflow
    assert "npm ci" in workflow
    assert "npm run typecheck" in workflow
    assert "npm run build" in workflow


def test_slow_test_workflow_installs_test_collection_dependencies() -> None:
    workflow = (WORKFLOWS / "slow-tests.yml").read_text(encoding="utf-8")

    assert "uv sync --frozen --extra dev --extra http" in workflow


def test_every_workflow_job_declares_explicit_permissions() -> None:
    jobs_without_permissions: list[str] = []

    for path, config in _workflow_configs():
        workflow_permissions = config.get("permissions")
        jobs = config.get("jobs", {})
        assert isinstance(jobs, dict)
        for job_name, job in jobs.items():
            assert isinstance(job, dict)
            if workflow_permissions is None and "permissions" not in job:
                jobs_without_permissions.append(f"{path.name}:{job_name}")

    assert jobs_without_permissions == []


def test_checkout_never_persists_github_credentials() -> None:
    insecure_checkouts: list[str] = []

    for path, config in _workflow_configs():
        jobs = config.get("jobs", {})
        assert isinstance(jobs, dict)
        for job_name, job in jobs.items():
            assert isinstance(job, dict)
            steps = job.get("steps", [])
            assert isinstance(steps, list)
            for step in steps:
                assert isinstance(step, dict)
                if str(step.get("uses", "")).startswith("actions/checkout@"):
                    options = step.get("with", {})
                    assert isinstance(options, dict)
                    if options.get("persist-credentials") is not False:
                        insecure_checkouts.append(f"{path.name}:{job_name}")

    assert insecure_checkouts == []


def test_third_party_actions_are_pinned_to_full_commit_shas() -> None:
    unpinned_actions: list[str] = []

    for path, config in _workflow_configs():
        jobs = config.get("jobs", {})
        assert isinstance(jobs, dict)
        for job_name, job in jobs.items():
            assert isinstance(job, dict)
            steps = job.get("steps", [])
            assert isinstance(steps, list)
            for step in steps:
                assert isinstance(step, dict)
                action = str(step.get("uses", ""))
                if not action or action.startswith("./"):
                    continue
                _name, separator, revision = action.rpartition("@")
                if separator != "@" or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
                    unpinned_actions.append(f"{path.name}:{job_name}:{action}")

    assert unpinned_actions == []


def test_macos_model_cache_survives_tooling_only_project_changes() -> None:
    workflow = (WORKFLOWS / "macos-smoke.yml").read_text(encoding="utf-8")

    assert "key: macos-hf-${{ runner.os }}-${{ hashFiles('pyproject.toml') }}" in workflow
    assert "restore-keys: |" in workflow
    assert "macos-hf-${{ runner.os }}-" in workflow


def test_ci_enforces_runtime_independence_and_definitive_memory_gate() -> None:
    workflow = (WORKFLOWS / "test.yml").read_text(encoding="utf-8")

    assert "runtime-independence:" in workflow
    assert "tests/test_independence.py" in workflow
    assert "memo definitive benchmark" in workflow
    assert "private-contract" not in workflow
    assert "CONTRACTS_TOKEN" not in workflow
    assert "consciousness-contracts" not in workflow


def test_security_policy_matches_current_release_and_opt_in_surfaces() -> None:
    policy = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "version"
    ]
    release_line = ".".join(version.split(".")[:2]) + ".x"

    assert release_line in policy
    assert "2.12.x" not in policy
    assert "No credentials" not in policy
    assert "MEMO_SECRET_STORAGE_ENABLED=1" in policy
    assert "Authorization: Bearer" in policy
    assert "/security/advisories/new" in policy
    assert "private vulnerability report" in policy.lower()


def test_readme_carries_the_mcp_registry_name_marker() -> None:
    # The MCP registry validates PyPI ownership by requiring
    # "mcp-name: <server.json name>" inside the package README; losing the
    # marker (as the #130 rewrite did) breaks registry publishes.
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    name = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))["name"]
    assert f"mcp-name: {name}" in readme


def test_readme_surface_counts_and_top_level_command_inventory_are_exact() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    heading = f"### All {len(cli.commands)} top-level CLI commands"
    start = readme.index(heading)
    block = readme[start : readme.index("</details>", start)]
    documented = set(re.findall(r"`([a-z][a-z0-9-]*)`", block))

    assert documented == set(cli.commands)
    agent_count, agent_tokens, _ = mcp_profile_token_cost("agent")
    core_count, core_tokens, _ = mcp_profile_token_cost("core")
    full_count, full_tokens, _ = mcp_profile_token_cost("full")
    assert f"| `agent` (default) | {agent_count} | {agent_tokens} |" in readme
    assert f"| `core` / `slim` | {core_count} | {core_tokens} |" in readme
    assert f"| `full` / `default` | {full_count} | {full_tokens} |" in readme
    assert f"versus **{full_count} tools / {full_tokens} tokens**" in readme
    assert f"default MCP surface is {agent_count} tools, not {full_count}" in readme
