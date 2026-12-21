# Basic Pitch ONNX model cache

This directory contains the official Spotify Basic Pitch ICASSP-2022 NMP model
serialized as ONNX:

```text
nmp.onnx   230,444 bytes
SHA256     2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec
```

Source: <https://github.com/spotify/basic-pitch>, tag `v0.4.0`.

The model is Apache-2.0; see `LICENSE.BasicPitch.txt`. The `ModelManager` stores
the same file at `<cache>/basic_pitch_icassp2022_onnx/nmp.onnx`, checks size and
SHA256 before use, and downloads it with Range-resume + a bounded overall
timeout when missing. A verified cache never touches the network.

The file is text-free, but may be redistributed under Apache-2.0 with its
license. This README and the license file are not included in the model's
download payload; they are repository documentation.
