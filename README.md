# KNOT-Stega

KNOT-Stega is a research implementation of keyed, content-adaptive image steganography.
It combines a counterfactual survival--slack router (CSSR), keyed norm-preserving
phase transport (KNPT), and reliability-weighted sparse syndrome consensus (RSSC).

## Quick start

Run these commands from the repository root.

```shell
python -m pip install -r requirements.txt
python demo.py --config configs/toy.json --output outputs/demo
```

The demo generates a cover image, embeds a message, and decodes it after JPEG
compression at quality 75. It saves the images in `outputs/demo/` and prints
the payload bit error rate and CRC result.

## Example benchmark

`configs/toy.json` uses 12 generated images and a 48-bit payload for this
example. The reported metrics describe this demonstration configuration.

```shell
python benchmark.py --config configs/toy.json --output outputs/toy_results.json
```

## Tests

```shell
python -m unittest discover -s tests -v
```
