# Contributing

Bug reports, difficult test images and pull requests are welcome. For a larger change, please open
an issue first.

## Set up

Follow "Development" in the [README](README.md#development), then run the three checks listed there.
CI runs the same checks on Windows, Linux and macOS.

## Where things are

- `src/vectorizer/stages/`: one module per stage, listed in `registry.py`
- `src/vectorizer/pipeline/`: parameters, stage interface, cached runner; independent of the UI
- `src/vectorizer/geometry/`: tracing, curve fitting, rendering and SVG text
- `src/vectorizer/mcp_server.py`: MCP tools for AI agents
- `src/vectorizer/web/`: FastAPI server and the plain HTML/CSS/JavaScript UI

To add a stage, write a parameters dataclass and a `run` function, then set both in `registry.py`.
The UI builds its controls from the dataclass. [How it works](docs/how-it-works.md) explains the
ideas behind the existing stages.

## Changing the output

- Compare before and after at high zoom, especially faces, hands and thin details. The error score
  alone misses visible problems.
- Add a test with a small generated image that shows the problem.
- Only add images that you have the right to publish.

Contributions are licensed under GPL-3.0, like the project.
