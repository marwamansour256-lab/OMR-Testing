# Raw scans

Original sheet images from *The Collection of Classical Music in the Arab World*. homr will read these and produce `.musicxml` files, which go into `input_xml/` for `dataset_builder.py`.

The images are **not stored in Git** (8.1 GB, too large for GitHub). Only this README is committed.

## Where the data lives

| Location | Path / link |
|---|---|
| Original copy (local) | `/home/marwa/Documents/raw-set` |
| Shared copy | _TODO: private Hugging Face dataset or Google Drive link_ |

## Get the data

Copy the scans into this folder:

```sh
cp /home/marwa/Documents/raw-set/*.png /home/marwa/Documents/raw-set/*.jpg raw_scans/
```

## Contents

| Files | Count | Size |
|---|---|---|
| `the-collection-of-classical-music-in-the-arab-world-000NN.png` (00002–00093) | 92 | 5.6 GB |
| `the-collection-of-classical-music-in-the-arab-world_0NNN.jpg` (0098–0186) | 90 | 2.6 GB |

About 7000 × 5500 px at 400 DPI, mostly two-page spreads.

The book may be under copyright: keep any shared copy private.
