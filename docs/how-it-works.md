# How it works

The pipeline has eight stages. Each one takes the results of the earlier stages and returns its
data plus a preview, so you can see where a problem starts. Changing a setting reruns only that
stage and the ones after it.

Colors are compared in OKLab, where distances roughly match what people see.

| Stage | Idea |
| --- | --- |
| 1. Clean up | Smooth colors only where neighbors already look alike, so edges stay sharp. Remove a solid background. |
| 2. Palette | Start from flat areas and grow them over the edge pixels. Antialiased pixels are never flat, so they cannot become colors. Thin details that are not a blend of their neighbors are rescued. |
| 3. Ink | Take the dark palette color that borders the most areas. Line art becomes filled shapes, not strokes, because line width varies. |
| 4. Base fills | Treat each patch enclosed by ink like a cell in a coloring book. Its main color continues slightly under the ink, so no gaps show. |
| 5. Shading | Everything in a cell that differs from its base color: highlights, blush, stripes. |
| 6. Edges | A pixel on an edge is a blend of both sides. The blend tells how much of the pixel each side covers, which places the boundary with sub-pixel precision. |
| 7. Curves | Find the corners first, then fit few cubic Béziers between them within an error tolerance. |
| 8. Export | Write the groups `border`, `base`, `shading` and `ink`, and compare the result with the original. |

## Design choices

- **No single color-merge threshold.** Too low leaves blotches, too high merges different colors.
  Neighboring areas are joined only where the image shows no real edge between them.
- **Similar dark colors stay apart.** Areas that touch with a real edge between them never share a
  color, so a dark dress does not melt into the ink.
- **Edges come from blended pixels.** Giving each pixel one color and tracing that makes wobbly
  outlines.
- **No AI models and no external tracer.** Tracing and curve fitting are in
  `src/vectorizer/geometry/`.
