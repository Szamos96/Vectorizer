# Comparison with other open source tracers

Measured in December 2026 on the five images in `samples/` (2048 × 2048 pixels). These are the
kind of images Vectorizer is made for, and they were chosen by its author. Expect different results
on photos, logos or painted art.

![Five details: original, Vectorizer, Potrace, VTracer and ImageTracer](images/comparison_details.png)

The details were picked where the results differ most, plus the robot's gauge, where Vectorizer is
weaker. They show Potrace with 16 layers, VTracer with its defaults, and ImageTracer with `detailed`
on white.

## Results

Average of the five images. Lower is better in every column.

| Tool and settings | Visibly different pixels | File size | Curves and lines |
| --- | ---: | ---: | ---: |
| **Vectorizer**, defaults | **2.07%** | 289 KB | **6,400** |
| Potrace, 16 color layers | 3.25% | 1,281 KB | 30,100 |
| Potrace, 32 color layers | 3.33% | 2,727 KB | 64,100 |
| ImageTracer, `detailed`, on white | 4.43% | 13,542 KB | 353,900 |
| VTracer, `cutout`, on white | 5.38% | 628 KB | 25,900 |
| VTracer, `layer_difference=12`, on white | 5.73% | 284 KB | 10,200 |
| VTracer, defaults | 9.47% | 368 KB | 13,700 |
| ImageTracer, defaults | 30.96% | 18,752 KB | 758,300 |

Visibly different pixels per image:

| Image | Vectorizer | Potrace, 16 layers | VTracer, tuned | ImageTracer, detailed |
| --- | ---: | ---: | ---: | ---: |
| `patchwork_wizard` | **1.82%** | 4.17% | 5.48% | 4.45% |
| `pretzel_raccoon` | **1.81%** | 3.09% | 5.81% | 3.66% |
| `professor_owl` | 3.45% | **3.17%** | 7.03% | 4.48% |
| `ranger_bear` | **1.24%** | 2.21% | 4.47% | 3.55% |
| `rusty_robot` | **2.01%** | 3.61% | 5.89% | 6.04% |

Where the visibly different pixels are, in red:

![Five whole characters with the errors of Vectorizer, Potrace and VTracer in red](images/comparison_whole.png)

## Where Vectorizer is weaker

- **Speed:** it needs 12 to 20 seconds per image. VTracer needs less than one second.
- **Fine texture:** it simplifies the speckled tweed of the owl's jacket. Potrace keeps more of it.
- **Faint highlights:** it drops the shine on the robot's gauge, which the other tools keep at least
  partly.
- **Range:** the other tools also accept images without outlines. Vectorizer is not made for those.

## Method

- Every SVG was drawn at 2048 × 2048 by the same browser (Microsoft Edge) on white, and compared
  with the original on white.
- A pixel counts as visibly different when its OKLab distance is above 0.05. Pixels that are empty
  in both pictures are ignored. Vectorizer's own export stage uses the same limit.
- Vectorizer ran with its defaults. For the other tools, many settings were tried and the table
  shows their defaults and their best results. "VTracer, tuned" is the most accurate setting whose
  files were no larger than Vectorizer's.
- "On white" means that the transparent background was replaced with white first. VTracer and
  ImageTracer were more accurate that way, but their SVG then has no transparent background.
- Potrace only traces black and white. The colors were reduced with Pillow (`MAXCOVERAGE`, 10
  k-means rounds), and stacked layers were traced from light to dark with `turdsize=8`, similar to
  tracing multiple colors in Inkscape. A different color reduction would change its results.

Versions: VTracer 1.1.0, imagetracerjs 1.2.6, and potracer 0.0.4, a Python port of Potrace.
