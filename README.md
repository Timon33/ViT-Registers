# Vision Transformers Need Registers: a from-scratch check

A plain PyTorch implementation of the DINOv2 vision transformer, with and without
register tokens, used to look at the attention artifacts described in
[Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588)
(Darcet et al., ICLR 2024). It loads the official pretrained weights; nothing is trained here.

Made for the master's seminar *Advanced Topics in Vision-Language Models* at TUM.

## Results

**One background patch takes over the `[CLS]` attention.** In DINOv2-Large without
registers, a single patch gets 61% (kingfisher) and 35% (cat) of the last block's `[CLS]`
attention over patches. With 4 registers, no patch gets more than 2%.

![[CLS] attention with and without registers](results/cls-attention.png)

**Its norm gives it away, but not at the output.** On the kingfisher, that patch jumps from a
norm of 10 at layer 17 to 177 at layer 18 and 601 at layer 23, then falls back among the other
patches at layer 24. Measuring only the last layer misses it. With registers, one register
carries the high norm instead, from layer 3 onwards.

![Token norms by layer](results/norms-by-layer.png)

These are two photos and one model size: an illustration, not a benchmark.

**The implementation matches the reference.** Outputs agree with the Hugging Face models to a
relative error below 1e-5 for Small and Large, with and without registers.

## Run it

```bash
uv sync
uv run python src/figures.py                      # the two figures above
uv run python src/experiment.py                   # per-model plots, Small and Large
uv run --with transformers python src/verify.py   # compare with the reference
```

The first run downloads the weights from Hugging Face (about 2.6 GB for all four models).
Everything runs on a CPU.

## Layout

```text
src/model.py         ViT with optional register tokens
src/load_weights.py  maps the official DINOv2 weights onto it
src/figures.py       the figures above
src/experiment.py    per-model attention and last-layer norm plots
src/visualize.py     plotting helpers
src/verify.py        check against the reference implementation
```

## Photos

Both CC0, from Wikimedia Commons:
[kingfisher](https://commons.wikimedia.org/wiki/File:Eisvogel_kingfisher.jpg) by Frank-2.0,
[cat](https://commons.wikimedia.org/wiki/File:A_cat_named_Couscous.jpg) by MarshyBoardwalk.
