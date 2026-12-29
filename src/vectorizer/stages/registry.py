"""The ordered list of all pipeline stages."""

from vectorizer.pipeline.stage import Stage
from vectorizer.stages import base, cleanup, curves, edges, export, ink, palette, shading

STAGES = (
    Stage(
        "cleanup",
        "Clean up",
        "Reduces noise inside flat areas, tidies transparency and removes a solid background.",
        cleanup.CleanupParams,
        cleanup.run,
        cleanup.suggest_params,
    ),
    Stage(
        "palette",
        "Palette",
        "Finds the flat areas and the real colors of the drawing.",
        palette.PaletteParams,
        palette.run,
        palette.suggest_params,
    ),
    Stage(
        "ink",
        "Ink",
        "Separates the dark line art as filled shapes.",
        ink.InkParams,
        ink.run,
    ),
    Stage(
        "base",
        "Base fills",
        "Fills the areas enclosed by ink with one color each and finds the sticker border.",
        base.BaseParams,
        base.run,
    ),
    Stage(
        "shading",
        "Shading",
        "Finds color areas with no ink between them, such as highlights and stripes.",
        shading.ShadingParams,
        shading.run,
    ),
    Stage(
        "edges",
        "Edges",
        "Places boundaries with sub-pixel precision, using the blended pixels of the original.",
        edges.EdgeParams,
        edges.run,
    ),
    Stage(
        "curves",
        "Curves",
        "Fits as few smooth curves as possible and keeps corners sharp.",
        curves.CurveParams,
        curves.run,
    ),
    Stage(
        "export",
        "Export",
        "Writes the layered SVG and compares it with the original.",
        export.ExportParams,
        export.run,
    ),
)
