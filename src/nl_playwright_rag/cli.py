from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from .config import ConfigError, load_settings
from .utils.fs import read_jsonl
from .pipeline.data_converter import convert_data
from .pipeline.ingest import ingest_project
from .pipeline.nl_extractor import extract_natural_language_flows
from .pipeline.orchestrator import run_all as run_all_pipeline, run_module as run_module_pipeline, run_file as run_file_pipeline
from .pipeline.playwright_generator import generate_playwright
from .pipeline.inspector import prepare_inspector_workflow
from .pipeline.locator_apply import apply_inspector_locators
from .pipeline.locator_modernizer import seed_playwright_locators
from .pipeline.repair import repair_playwright
from .pipeline.strict_validator import validate_nl_flows, validate_playwright_project
from .pipeline.generated_validator import validate_generated_playwright
from .pipeline.contract import load_contract
from .pipeline.module_utils import contract_modules, normalize_module_name, normalize_source_file, source_file_matches

app = typer.Typer(help="Selenium Java POM → Natural Language → Playwright TypeScript RAG migrator")
console = Console()


def settings_from_options(env_file: Optional[Path], offline: bool) :
    return load_settings(env_file=env_file, offline_override=True if offline else None)


def path_options_to_source_files(java_file: list[Path] | None) -> list[str]:
    return [normalize_source_file(str(item)) for item in (java_file or []) if str(item).strip()]


@app.command("ingest")
def ingest_cmd(
    selenium_dir: Path = typer.Option(..., "--selenium-dir", help="Path to Selenium Java POM project"),
    workspace: Path = typer.Option(..., "--workspace", help="Workspace folder for chunks/vector store"),
    env_file: Optional[Path] = typer.Option(None, "--env-file", help="Optional .env path"),
    offline: bool = typer.Option(False, "--offline", help="Use deterministic offline embeddings for smoke test"),
):
    try:
        settings = settings_from_options(env_file, offline)
        manifest = ingest_project(selenium_dir, workspace, settings)
        console.print(manifest)
    except (ConfigError, Exception) as exc:
        console.print(f"[red]Ingest failed:[/red] {exc}")
        raise typer.Exit(code=1)


@app.command("extract-nl")
def extract_nl_cmd(
    workspace: Path = typer.Option(..., "--workspace", help="Workspace folder created by ingest"),
    env_file: Optional[Path] = typer.Option(None, "--env-file", help="Optional .env path"),
    offline: bool = typer.Option(False, "--offline", help="Use deterministic offline NL generation for smoke test"),
    module: Optional[str] = typer.Option(None, "--module", help="Generate NL only for this detected module"),
    java_file: list[Path] = typer.Option([], "--java-file", help="Generate NL only for this Java source file. Repeat for multiple files. Relative path, absolute path, or basename is accepted."),
    workers: Optional[int] = typer.Option(None, "--workers", help="Parallel workers for NL generation; defaults to NL_MAX_WORKERS"),
    force: bool = typer.Option(False, "--force", help="Regenerate even when cached NL output is unchanged"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Disable NL generation cache for this run"),
    fast_deterministic: bool = typer.Option(False, "--fast-deterministic", help="Skip LLM calls and generate exact contract/page-method based test steps. Fastest mode for debugging."),
):
    try:
        settings = settings_from_options(env_file, offline)
        extract_natural_language_flows(workspace, settings, module=module, source_files=path_options_to_source_files(java_file), workers=workers, force=force, cache_enabled=not no_cache, fast_deterministic=fast_deterministic)
    except (ConfigError, Exception) as exc:
        console.print(f"[red]NL extraction failed:[/red] {exc}")
        raise typer.Exit(code=1)


@app.command("generate-functional-testcases")
def generate_functional_testcases_cmd(
    workspace: Path = typer.Option(..., "--workspace", help="Workspace folder created by ingest"),
    env_file: Optional[Path] = typer.Option(None, "--env-file", help="Optional .env path"),
    offline: bool = typer.Option(False, "--offline", help="Use deterministic offline test-step generation"),
    module: Optional[str] = typer.Option(None, "--module", help="Generate functional testcases only for this detected module"),
    java_file: list[Path] = typer.Option([], "--java-file", help="Generate functional testcases only for this Java source file. Repeat for multiple files. Relative path, absolute path, or basename is accepted."),
    workers: Optional[int] = typer.Option(None, "--workers", help="Parallel workers for faster NL testcase generation; defaults to NL_MAX_WORKERS"),
    force: bool = typer.Option(False, "--force", help="Regenerate even when cached NL output is unchanged"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Disable NL generation cache for this run"),
    fast_deterministic: bool = typer.Option(False, "--fast-deterministic", help="Skip LLM calls and generate exact contract/page-method based test steps. Fastest mode for debugging."),
):
    """Alias for extract-nl that writes Markdown files under functional_testcases/."""
    try:
        settings = settings_from_options(env_file, offline)
        extract_natural_language_flows(workspace, settings, module=module, source_files=path_options_to_source_files(java_file), workers=workers, force=force, cache_enabled=not no_cache, fast_deterministic=fast_deterministic)
    except (ConfigError, Exception) as exc:
        console.print(f"[red]Functional testcase generation failed:[/red] {exc}")
        raise typer.Exit(code=1)



@app.command("convert-data")
def convert_data_cmd(
    workspace: Path = typer.Option(..., "--workspace", help="Workspace folder created by ingest"),
    output_dir: Path = typer.Option(..., "--output-dir", help="Generated Playwright project folder"),
):
    try:
        convert_data(workspace, output_dir)
    except Exception as exc:
        console.print(f"[red]Data conversion failed:[/red] {exc}")
        raise typer.Exit(code=1)


@app.command("generate-playwright")
def generate_playwright_cmd(
    workspace: Path = typer.Option(..., "--workspace", help="Workspace with NL flows"),
    output_dir: Path = typer.Option(..., "--output-dir", help="Generated Playwright project folder"),
    env_file: Optional[Path] = typer.Option(None, "--env-file", help="Optional .env path"),
    offline: bool = typer.Option(False, "--offline", help="Use deterministic offline Playwright generator"),
    module: Optional[str] = typer.Option(None, "--module", help="Generate Playwright only for this detected module"),
    java_file: list[Path] = typer.Option([], "--java-file", help="Generate Playwright only for NL flows from this Java source file. Repeat for multiple files."),
):
    try:
        settings = settings_from_options(env_file, offline)
        generate_playwright(workspace, output_dir, settings, module=module, source_files=path_options_to_source_files(java_file))
    except (ConfigError, Exception) as exc:
        console.print(f"[red]Playwright generation failed:[/red] {exc}")
        raise typer.Exit(code=1)


@app.command("prepare-inspector")
def prepare_inspector_cmd(
    workspace: Path = typer.Option(..., "--workspace", help="Workspace folder with migration contract"),
    output_dir: Path = typer.Option(..., "--output-dir", help="Generated Playwright project folder"),
    validate: bool = typer.Option(False, "--validate", help="Run strict validation after adding inspector workflow"),
):
    try:
        report = prepare_inspector_workflow(workspace, output_dir, validate=validate)
        console.print(report)
    except Exception as exc:
        console.print(f"[red]Inspector workflow preparation failed:[/red] {exc}")
        raise typer.Exit(code=1)


@app.command("apply-inspector-locators")
def apply_inspector_locators_cmd(
    output_dir: Path = typer.Option(..., "--output-dir", help="Generated Playwright project folder"),
):
    try:
        report = apply_inspector_locators(output_dir)
        console.print(report)
    except Exception as exc:
        console.print(f"[red]Applying inspector locators failed:[/red] {exc}")
        raise typer.Exit(code=1)


@app.command("modernize-locators")
def modernize_locators_cmd(
    workspace: Path = typer.Option(..., "--workspace", help="Workspace folder with migration contract"),
    output_dir: Path = typer.Option(..., "--output-dir", help="Generated Playwright project folder"),
    module: Optional[str] = typer.Option(None, "--module", help="Modernize locators only for this module"),
    force: bool = typer.Option(False, "--force", help="Overwrite existing catalog locators"),
    no_apply: bool = typer.Option(False, "--no-apply", help="Only update locator-catalog.json, do not modify src/pages/*.ts"),
):
    """Seed/update Playwright-native locator objects in src/pages/*.ts from contract evidence."""
    try:
        report = seed_playwright_locators(workspace, output_dir, module=module, apply=not no_apply, force=force)
        console.print(report)
    except Exception as exc:
        console.print(f"[red]Locator modernization failed:[/red] {exc}")
        raise typer.Exit(code=1)


@app.command("repair-playwright")
def repair_playwright_cmd(
    workspace: Path = typer.Option(..., "--workspace", help="Workspace folder"),
    output_dir: Path = typer.Option(..., "--output-dir", help="Generated Playwright project folder"),
    env_file: Optional[Path] = typer.Option(None, "--env-file", help="Optional .env path"),
    offline: bool = typer.Option(False, "--offline", help="Do not call LLM repair"),
):
    try:
        settings = settings_from_options(env_file, offline)
        result = repair_playwright(workspace, output_dir, settings)
        console.print(result)
    except (ConfigError, Exception) as exc:
        console.print(f"[red]Repair failed:[/red] {exc}")
        raise typer.Exit(code=1)


@app.command("validate-strict")
def validate_strict_cmd(
    workspace: Path = typer.Option(..., "--workspace", help="Workspace folder"),
    output_dir: Path = typer.Option(..., "--output-dir", help="Generated Playwright project folder"),
    module: Optional[str] = typer.Option(None, "--module", help="Validate only this module"),
    java_file: list[Path] = typer.Option([], "--java-file", help="Validate only outputs mapped from this Java source file. Repeat for multiple files."),
):
    try:
        source_files = path_options_to_source_files(java_file)
        nl_report = validate_nl_flows(workspace, raise_on_error=False, module=module, source_files=source_files)
        pw_report = validate_playwright_project(workspace, output_dir, raise_on_error=False, module=module, source_files=source_files)
        console.print({"nl": nl_report, "playwright": pw_report})
        if nl_report.get("status") != "passed" or pw_report.get("status") != "passed":
            raise typer.Exit(code=1)
    except Exception as exc:
        console.print(f"[red]Strict validation failed:[/red] {exc}")
        raise typer.Exit(code=1)


@app.command("validate-generated-playwright")
def validate_generated_playwright_cmd(
    output_dir: Path = typer.Option(..., "--output-dir", help="Generated Playwright project folder"),
    install: bool = typer.Option(False, "--install", help="Run npm install before validation if needed"),
):
    """Run generated Playwright compile and framework checks after generation."""
    try:
        result = validate_generated_playwright(output_dir, install=install)
        console.print(result)
    except Exception as exc:
        console.print(f"[red]Generated Playwright validation failed:[/red] {exc}")
        raise typer.Exit(code=1)


@app.command("list-java-files")
def list_java_files_cmd(
    workspace: Path = typer.Option(..., "--workspace", help="Workspace folder created by ingest"),
    kind: Optional[str] = typer.Option(None, "--kind", help="Optional filter: test_file, page_file, support_file"),
):
    """List detected Java files, including root-level/outside-folder files, with test counts."""
    try:
        chunks = read_jsonl(workspace / "chunks.jsonl")
        files: dict[str, dict] = {}
        for c in chunks:
            file = str(c.get("file") or "")
            if not file.endswith(".java"):
                continue
            item = files.setdefault(file, {"file": file, "kind": None, "className": c.get("className"), "module": c.get("metadata", {}).get("module"), "testMethods": [], "pageMethods": [], "supportMethods": []})
            if c.get("methodName") is None:
                item["kind"] = c.get("kind")
                item["className"] = c.get("className")
                item["module"] = c.get("metadata", {}).get("module")
            elif c.get("kind") == "test_method":
                item["testMethods"].append(c.get("methodName"))
            elif c.get("kind") == "page_method":
                item["pageMethods"].append(c.get("methodName"))
            elif c.get("kind") == "support_method":
                item["supportMethods"].append(c.get("methodName"))
        rows = list(files.values())
        if kind:
            rows = [r for r in rows if r.get("kind") == kind]
        rows = sorted(rows, key=lambda r: r["file"])
        console.print({"javaFiles": rows, "count": len(rows), "note": "Use --java-file with generate-functional-testcases/run-file/generate-playwright for file-scoped generation."})
    except Exception as exc:
        console.print(f"[red]List Java files failed:[/red] {exc}")
        raise typer.Exit(code=1)


@app.command("list-modules")
def list_modules_cmd(
    workspace: Path = typer.Option(..., "--workspace", help="Workspace folder created by ingest"),
):
    """List detected modules from the migration contract."""
    try:
        contract = load_contract(workspace)
        modules = contract_modules(contract)
        if not modules:
            console.print("[yellow]No modules detected. Run ingest first.[/yellow]")
            return
        console.print({"modules": modules})
    except Exception as exc:
        console.print(f"[red]List modules failed:[/red] {exc}")
        raise typer.Exit(code=1)


@app.command("run-file")
def run_file_cmd(
    selenium_dir: Path = typer.Option(..., "--selenium-dir", help="Path to Selenium Java POM project"),
    workspace: Path = typer.Option(..., "--workspace", help="Workspace folder"),
    output_dir: Path = typer.Option(..., "--output-dir", help="Generated Playwright project folder"),
    java_file: list[Path] = typer.Option(..., "--java-file", help="Java source file to migrate. Repeat for multiple files. Works for root-level/outside-folder files too."),
    module: Optional[str] = typer.Option(None, "--module", help="Optional module filter combined with Java file filter"),
    env_file: Optional[Path] = typer.Option(None, "--env-file", help="Optional .env path"),
    offline: bool = typer.Option(False, "--offline", help="Use deterministic offline smoke-test mode"),
    workers: Optional[int] = typer.Option(None, "--workers", help="Parallel workers for NL testcase generation"),
    force_nl: bool = typer.Option(False, "--force-nl", help="Regenerate NL testcase files even if cache is valid"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Disable NL testcase cache for this run"),
    fast_deterministic: bool = typer.Option(False, "--fast-deterministic", help="Skip LLM calls for NL testcase creation; use contract/page-method based steps."),
):
    """Run ingest → Java-file-scoped NL functional testcases → Java-file-scoped Playwright generation."""
    try:
        settings = settings_from_options(env_file, offline)
        source_files = path_options_to_source_files(java_file)
        run_file_pipeline(selenium_dir, workspace, output_dir, settings, source_files, module=module, workers=workers, force_nl=force_nl, cache_enabled=not no_cache, fast_deterministic=fast_deterministic)
    except (ConfigError, Exception) as exc:
        console.print(f"[red]File pipeline failed:[/red] {exc}")
        raise typer.Exit(code=1)


@app.command("run-module")
def run_module_cmd(
    selenium_dir: Path = typer.Option(..., "--selenium-dir", help="Path to Selenium Java POM project"),
    workspace: Path = typer.Option(..., "--workspace", help="Workspace folder"),
    output_dir: Path = typer.Option(..., "--output-dir", help="Generated Playwright project folder"),
    module: str = typer.Option(..., "--module", help="Detected module name, for example login or order-management"),
    env_file: Optional[Path] = typer.Option(None, "--env-file", help="Optional .env path"),
    offline: bool = typer.Option(False, "--offline", help="Use deterministic offline smoke-test mode"),
    workers: Optional[int] = typer.Option(None, "--workers", help="Parallel workers for NL testcase generation"),
    force_nl: bool = typer.Option(False, "--force-nl", help="Regenerate NL testcase files even if cache is valid"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Disable NL testcase cache for this run"),
    fast_deterministic: bool = typer.Option(False, "--fast-deterministic", help="Skip LLM calls for NL testcase creation; use contract/page-method based steps."),
):
    """Run ingest → module NL functional testcases → module Playwright generation."""
    try:
        settings = settings_from_options(env_file, offline)
        run_module_pipeline(selenium_dir, workspace, output_dir, settings, normalize_module_name(module), workers=workers, force_nl=force_nl, cache_enabled=not no_cache, fast_deterministic=fast_deterministic)
    except (ConfigError, Exception) as exc:
        console.print(f"[red]Module pipeline failed:[/red] {exc}")
        raise typer.Exit(code=1)


@app.command("run-all")
def run_all_cmd(
    selenium_dir: Path = typer.Option(..., "--selenium-dir", help="Path to Selenium Java POM project"),
    workspace: Path = typer.Option(..., "--workspace", help="Workspace folder"),
    output_dir: Path = typer.Option(..., "--output-dir", help="Generated Playwright project folder"),
    env_file: Optional[Path] = typer.Option(None, "--env-file", help="Optional .env path"),
    offline: bool = typer.Option(False, "--offline", help="Use deterministic offline smoke-test mode"),
    workers: Optional[int] = typer.Option(None, "--workers", help="Parallel workers for NL testcase generation"),
    force_nl: bool = typer.Option(False, "--force-nl", help="Regenerate NL testcase files even if cache is valid"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Disable NL testcase cache for this run"),
    fast_deterministic: bool = typer.Option(False, "--fast-deterministic", help="Skip LLM calls for NL testcase creation; use contract/page-method based steps."),
):
    try:
        settings = settings_from_options(env_file, offline)
        run_all_pipeline(selenium_dir, workspace, output_dir, settings, workers=workers, force_nl=force_nl, cache_enabled=not no_cache, fast_deterministic=fast_deterministic)
    except (ConfigError, Exception) as exc:
        console.print(f"[red]Pipeline failed:[/red] {exc}")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
