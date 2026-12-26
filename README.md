# Eigenfaces with SVD

Recognize a face using 12 numbers instead of 10,304 pixels.

This project uses singular value decomposition (SVD) to find the patterns that a set of face photos share. Each pattern is called an eigenface. A photo is then described by how much of each eigenface it contains, and two photos match when those numbers are close.

**[Watch the 5-minute presentation](video/presentation.mp4)** (in Indonesian) · [Read the report source](reports/report.tex) · [Read the code](main.py)

## The first six eigenfaces

![Six ghostly gray faces, each showing a different pattern of light and dark](reports/images/eigenfaces.png)

Each one captures a way the training photos differ from the average face, such as lighting, hair or glasses.

## How it works

1. Flatten each 92 × 112 photo into a list of 10,304 pixel values.
2. Subtract the average face, so only the differences are left.
3. Run SVD on the training photos. The columns of `U` are the eigenfaces, with the most important first.
4. Keep the first `k` eigenfaces and describe every photo with `k` numbers.
5. Label each test photo with the person in the closest training photo.

## Results

The data is 6 people from the ORL face database, with 4 training photos and 4 test photos each.

| Eigenfaces kept (`k`) | Test photos recognized |
| --- | --- |
| 12 | 24 of 24 |
| 24 | 24 of 24 |

The test is small: one mistake would lower the score by about 4 points. The report and the video show 96% for `k = 24`. They used a different split of the same photos, because the script used to read files in whatever order the disk returned them. It now sorts them, so every computer gets the same result.

### Rebuilding a face

A photo can also be rebuilt from its `k` numbers. This is a test photo, so the eigenfaces were made without it.

| `k = 12` | `k = 24` |
| --- | --- |
| ![A test photo beside its blurry reconstruction from 12 eigenfaces](reports/images/reconstruction_k12.png) | ![A test photo beside its blurry reconstruction from 24 eigenfaces](reports/images/reconstruction_k24.png) |

The result is recognizable but not sharp. Going from 12 to 24 changes little, because the training set has only 24 photos to learn from.

## Run it

You need [uv](https://docs.astral.sh/uv/). It installs the right Python version and packages.

```bash
uv run main.py
```

The first run downloads the photos (4 MB) into `datasets/`. The script prints the scores and saves the figures in `reports/images/`.

## Credits

Made for the Linear Algebra course (MA3022) at Institut Teknologi Bandung in 2025.

The photos come from the [ORL Database of Faces](https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html), Olivetti Research Laboratory, Cambridge. They were first used in F. Samaria and A. Harter, "Parameterisation of a stochastic model for human face identification", 2nd IEEE Workshop on Applications of Computer Vision, 1994.
