# Demo dataset

This directory contains 60 deterministic demo photos downloaded from
[Lorem Picsum](https://picsum.photos/). It is intended only for practicing
dataset inspection and visualization.

The photos are split into three labels according to requested dimensions:

- `landscape`: 20 images, 320 x 240 pixels
- `square`: 20 images, 256 x 256 pixels
- `portrait`: 20 images, 240 x 320 pixels

`annotations.csv` maps each filename to its label. The labels describe image
shape, not image content.

The images were retrieved with deterministic seed URLs such as:

```text
https://picsum.photos/seed/demo-landscape-01/320/240
```

Lorem Picsum serves images sourced from Unsplash. This demo must not be
described as part of the Oxford-IIIT Pet dataset. See the service's own usage
and image attribution information before redistributing the files outside this
coursework repository.
