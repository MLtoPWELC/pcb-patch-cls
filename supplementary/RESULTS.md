# Supplementary results (paper IC604)

This file holds results that are not part of the paper's core claim but that the paper refers to.
Every number below is taken from `results/*.json` in this repository; `revision_numbers.py` prints the
same figures with their source file, and `make_tables.py` regenerates the LaTeX rows.

The paper cites this file from Section IV-D and from the closing paragraph. Repository:
https://github.com/MLtoPWELC/pcb-patch-cls

---

## S1. Capacity below 34k: depth, dilation and width

All rows are nine-class, 96x96, seed 42, 250 epochs, augmentation as in Section III-E of the paper.
The reference row is the adopted architecture without the translation augmentation, so that depth is
the only variable.

| Variant | Params | MACs | mAP | Lat. (ms) |
|---|---|---|---|---|
| depth 2 (reference) | 34.3k | 2.86M | 0.8991 | 1.39 |
| depth 1 (half the blocks) | 14.5k | 1.18M | 0.8009 | 0.80 |
| depth 1, dilation 1/2/4 on the stride-2 layers | 14.5k | 1.18M | 0.6393 | 0.79 |
| depth 1, width x1.5 | 30.2k | 2.38M | 0.8319 | 0.84 |

Reading: halving the depth costs 9.8 points; restoring the receptive field with dilation on the
downsampling layers costs a further 16 points, because a stride-2 layer with dilation 8 samples only
every eighth input position; spending the same budget on width recovers 3.1 of the 9.8. Depth, not
dilation, is what provides capacity at this scale. Source files: `results/edepth/*.json`,
`results/e250/multi9_lightpcb_aux-none_w1.0_s42_dil111.json`.

## S2. Training budget, model by model

mAP on the released validation split. The 60- and 250-epoch columns are three-seed means; 150 and 400
are seed 42. The 60-epoch column runs each model in its final configuration at that budget, so the two
columns are comparable row by row.

| Model | 60 ep | 150 ep | 250 ep | 400 ep |
|---|---|---|---|---|
| ShuffleNetV2 x0.5 | 0.707 | 0.8221 | 0.8453* | -- |
| Ours (34.3k) | 0.811 | 0.8691 | 0.9088* | 0.9164 |
| MobileNetV3-Small | 0.855 | 0.8673 | 0.8693* | -- |
| ResNet18 | 0.917 | 0.9233 | 0.9217* | -- |

Values marked with an asterisk are the three-seed means of Table I of the paper. The two compact models
are still gaining between 150 and 250 epochs, MobileNetV3-Small is flat and ResNet18 drifts down by 0.16
points, which is the observation the paper reports as contribution (iv). Source: `results/e60`,
`e150`, `e250`, `e400`.

## S3. Quantized export

The fp32 ONNX graph (opset 17, 139.5 kB) runs at 0.12 ms per patch at 96x96 under ONNX Runtime 1.32,
single thread, batch 1. Dynamic int8 quantization (`onnxruntime.quantization.quantize_dynamic`,
QInt8 weights) halves the file to 70.9 kB and *increases* the time to 1.69 ms at 96x96 and 2.87 ms at
128x128, with a maximum output deviation of 9e-7. The graph is depthwise-convolution bound, so weight
quantization does not pay for the Cast/Dequantize nodes it inserts; a static QDQ scheme with
calibration data would be the next thing to try. Source: `results/runtime_onnx.json`, reproduced by
`export_runtime.py`.

## S4. Per-class error counts (seed 42)

Per-category F1 at the operating threshold, in descending order: hole breakout 0.96, conductor
scratch 0.91, base-material foreign object 0.90, short 0.86, open 0.83, spurious copper 0.81, spur 0.80,
mouse bite 0.73, conductor foreign object 0.69; macro 0.83. These are the values plotted in the paper's
Fig. 4 and tabulated in `paper/figs/per_class.csv` (`class,support,tp,fp,fn,precision,recall,f1`).

Silence (no category above threshold): 53 of 337 mouse-bite windows (16%) and 53 of 259
conductor-foreign-object windows (20%). Largest substitution: an open returned for a mouse bite
(19 windows) or for a conductor foreign object (15). Sources: `paper/figs/error_analysis.md` for the
counts, `results/e250/multi9_lightpcb_aux-none_w1.0_s42_dil111_sh12.json` (`best.per_class`) for the
raw scores, `make_fig_perclass.py` for the figure.

## S5. Window displacement

Validation mAP when the extraction window is displaced by 20 and 40 pixels from the anchor box, seed
42: 3.0 and 12.6 points lost without the translation augmentation, 1.4 and 10.9 with it. Produced by
`audit_shift.py`; the same probe is what the note under Table IV of the paper quotes.

## S6. Protocol details not in the paper

- Thresholds: one global value per model, tuned on the validation split; 0.80 for ours at 96x96.
- Latency: batch 1, one Intel Core i7-12700F core at 2.10 GHz, PyTorch 2.15.0, one thread, mean of 50
  runs after 10 warm-ups.
- MACs: forward hooks over all convolutions and the linear head.
- Seeds: 42, 43, 44 for every row of Tables I-II; the input-size and depth runs use 42 alone.
