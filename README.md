# Vectorizer

Turns flat, clean-outlined character art into clean, layered SVG. It runs entirely on your
computer, without AI models.

![A raccoon with a pretzel, original PNG and vectorized SVG, whole and zoomed in](docs/images/before_after.png)

- **Layered output:** the SVG has separate groups for `border`, `base`, `shading` and `ink`
- **Smooth edges:** boundaries are placed with sub-pixel precision, using the antialiased pixels
- **Small details survive:** thin lines and tiny shapes are kept, corners stay sharp
- **Sticker-friendly:** removes a solid background, and can keep or remove the white sticker border
- **Nothing hidden:** a web app shows all eight stages, with settings and a before/after slider
- **Works with AI agents:** includes an MCP server

**Good for** stickers, mascots and cartoon characters with dark outlines and flat colors.
**Not for** photos, painterly images, soft gradients or art without outlines.

## Comparison

At full size, the results look almost the same. Here, every visibly wrong pixel is marked in red, so
less red is better:

![Five whole characters with the errors of Vectorizer, Potrace and VTracer in red](docs/images/comparison_whole.png)

Zoomed in, at places where the results differ most:

![Five details: original, Vectorizer, Potrace, VTracer and ImageTracer](docs/images/comparison_details.png)

Vectorizer keeps lines smooth and colors clean. The last row shows a weak spot: it drops the faint
shine on the gauge. It also simplifies fine textures such as the owl's tweed, and it is slower, with
12 to 20 seconds per image where VTracer needs less than one.

The details show VTracer with its defaults. Its ragged outer edges come from the transparent
background and mostly disappear if you fill the background with white first, as in the "tuned"
column above. [Measurements, settings and method](docs/comparison.md)

## Install

You need [Python 3.13](https://www.python.org/downloads/) or newer. Download or clone this
repository, open a terminal in its folder, and run:

Windows (PowerShell):

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install .
```

Linux and macOS:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

## Use

### Web app

```sh
vectorizer serve
```

This opens http://127.0.0.1:8000. Drop in a PNG, JPEG, WebP or BMP image, step through the stages,
and download the SVG from the last one. The server only accepts connections from your own computer.

![Zooming in and dragging the slider in the web app: blocky pixels of the PNG on the left, smooth SVG on the right](docs/images/web_app.gif)

### Command line

```sh
vectorizer run samples/pretzel_raccoon.png
vectorizer run samples/pretzel_raccoon.png --set export.border=remove --set palette.min_detail=20
```

This saves every stage's preview in `output/pretzel_raccoon/`. The finished file is `8_export_svg.svg`.

### AI agents (MCP)

The agent starts the server itself; the web app does not need to run. There are two tools:
`vectorize_image` converts an image file and returns a preview, and `list_settings` lists the
available settings.

Claude Code, for all projects (use the full path of your own folder):

```sh
claude mcp add --scope user vectorizer -- /path/to/vectorizer/.venv/bin/python -m vectorizer mcp
```

Other agents, in their MCP configuration:

```json
{
  "mcpServers": {
    "vectorizer": {
      "command": "/path/to/vectorizer/.venv/bin/python",
      "args": ["-m", "vectorizer", "mcp"]
    }
  }
}
```

On Windows, the Python path is `C:\path\to\vectorizer\.venv\Scripts\python.exe`. In JSON, write each
backslash twice.

## How it works

Clean up → Palette → Ink → Base fills → Shading → Edges → Curves → Export

[How it works](docs/how-it-works.md) explains the idea behind each stage.

## Development

In the activated environment:

```sh
python -m pip install -r requirements-dev.txt
python -m pip install --no-deps -e .

python -m pytest
python -m ruff check .
python -m ruff format --check .
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the code layout and how to report a bad result.

## License

[GPL-3.0](LICENSE), including the pictures in `samples/`. Images that you convert stay yours.
