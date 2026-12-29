"""Command line: run the web app or the MCP server, or process images and save the previews."""

import argparse
import json
import logging
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from vectorizer.image_io import ImageLoadError, encode_png, load_image
from vectorizer.pipeline.params import ParameterError
from vectorizer.pipeline.runner import Pipeline
from vectorizer.stages.registry import STAGES

logger = logging.getLogger(__name__)

HOST = "127.0.0.1"
DEFAULT_PORT = 8000


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the command line and return the exit code."""
    options = _build_parser().parse_args(arguments)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if options.command == "serve":
        return _serve(options.port, open_browser=not options.no_browser)
    if options.command == "mcp":
        return _serve_agents()
    return _run_files(options.images, options.output, options.set)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vectorizer", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="start the web app on this computer")
    serve.add_argument("--port", type=int, default=DEFAULT_PORT)
    serve.add_argument("--no-browser", action="store_true", help="do not open a browser")

    commands.add_parser("mcp", help="serve AI agents over stdin and stdout (started by the agent)")

    run = commands.add_parser("run", help="process images and save the previews")
    run.add_argument("images", nargs="+", type=Path)
    run.add_argument("-o", "--output", type=Path, default=Path("output"))
    run.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="STAGE.NAME=VALUE",
        help="change a parameter, for example --set palette.min_detail=20",
    )
    return parser


def _serve(port: int, *, open_browser: bool) -> int:
    import uvicorn

    from vectorizer.web.app import create_app

    url = f"http://{HOST}:{port}"
    logger.info("Vectorizer is at %s (stop with Ctrl+C)", url)
    if open_browser:
        webbrowser.open(url)
    uvicorn.run(create_app(), host=HOST, port=port, log_level="warning")
    return 0


def _serve_agents() -> int:
    from vectorizer.mcp_server import create_server

    create_server().run()
    return 0


def _run_files(images: Sequence[Path], output: Path, settings: Sequence[str]) -> int:
    last_stage = [stage.id for stage in STAGES if stage.run is not None][-1]
    try:
        values = _parse_settings(settings)
        for path in images:
            pipeline = Pipeline(load_image(path.read_bytes(), path.name), STAGES)
            folder = output / path.stem
            folder.mkdir(parents=True, exist_ok=True)
            for number, result in enumerate(pipeline.run(last_stage, values), start=1):
                target = folder / f"{number}_{result.stage_id}.png"
                target.write_bytes(encode_png(result.output.preview))
                for name, view in result.output.views.items():
                    if isinstance(view, str):
                        vector = target.with_name(f"{target.stem}_{name.lower()}.svg")
                        vector.write_text(view, encoding="utf-8")
                info = target.with_suffix(".json")
                info.write_text(json.dumps(result.output.info, indent=2), encoding="utf-8")
            logger.info("%s: previews saved in %s", path.name, folder)
    except (OSError, ImageLoadError, ParameterError) as error:
        logger.error("%s", error)
        return 1
    return 0


def _parse_settings(settings: Sequence[str]) -> dict[str, dict[str, object]]:
    values: dict[str, dict[str, object]] = {}
    known = {stage.id for stage in STAGES if stage.run is not None}
    for setting in settings:
        target, separator, text = setting.partition("=")
        stage_id, dot, name = target.partition(".")
        if not (separator and dot) or stage_id not in known:
            raise ParameterError(f"Expected STAGE.NAME=VALUE, got {setting!r}")
        try:
            value: object = float(text)
        except ValueError:
            value = text
        values.setdefault(stage_id, {})[name] = value
    return values
