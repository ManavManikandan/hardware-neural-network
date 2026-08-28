# Hardware Neural Network — ECG Arrhythmia Classifier on FPGA

A 4-layer MLP that classifies ECG heartbeats into 5 arrhythmia classes, trained in Python and implemented in Verilog for the Xilinx Basys3 (Artix-7). One shared multiply-accumulate unit is time-multiplexed across every neuron in the network, sequenced by a top-level FSM.

## What it does

Given 187 samples of a single ECG beat, the network predicts one of 5 classes from the MIT-BIH Arrhythmia Database:

| Class | Meaning |
|-------|---------|
| 0 | Normal (N) |
| 1 | Supraventricular ectopic (S) |
| 2 | Ventricular ectopic (V) |
| 3 | Fusion (F) |
| 4 | Unknown / paced (Q) |

On the Basys3, the prediction is displayed on `LED[2:0]` with `LED[15]` pulsing when the result is valid.

## Architecture

```
Input (187)  →  FC + ReLU (128)  →  FC + ReLU (64)  →  FC + ReLU (32)  →  FC (5)  →  argmax
```

- **Fixed-point format:** Q8.8 (16-bit signed, 8 integer bits, 8 fractional bits). Chosen to give enough dynamic range for post-normalization activations while keeping DSP inference cheap.
- **Weight storage:** trained float weights are quantized in Python and exported as `$readmemh`-compatible hex files, then loaded into BRAM at synthesis via `initial` blocks in `nn_top.v`.
- **Compute:** a single `mac_unit` accumulates one product per clock. The top-level FSM walks `(neuron_idx, input_idx)` across each layer sequentially, reusing the same accumulator throughout the whole network.
- **Activations:** ReLU with negative-clamp and saturation on overflow for hidden layers; raw scores + argmax on the output layer.

### Latency

At a 100 MHz clock:

| Layer | Cycles | |
|-------|-------:|---|
| Layer 1 | 128 × 187 = 23,936 | |
| Layer 2 |  64 × 128 =  8,192 | |
| Layer 3 |  32 ×  64 =  2,048 | |
| Layer 4 |   5 ×  32 =    160 | |
| **Total** | **~34,336** | **≈ 343 µs / inference** |

This is a deliberate area/latency trade — one MAC keeps LUT and DSP usage low so the whole thing fits comfortably in an Artix-7. A parallel version would be a few orders of magnitude faster but wouldn't fit on this board.

## Repo layout

```
.
├── nn_top.v              Top-level FSM + all layer logic + Basys3 wrapper
├── neuron.v              Single sequential neuron (uses mac_unit + relu)
├── mac_unit.v            Shared multiply-accumulate with fixed-point shift
├── activations.v         ReLU and argmax modules
├── tb_nn_top.v           Testbench — loads one ECG beat, prints predicted class
├── neuralnet.ipynb       Training notebook (Python / Keras)
├── generate_hex.py       Quantize trained weights → Q8.8 hex for $readmemh
├── saved_model/          Trained weights as .npy (W1..W4, b1..b4, layer_sizes)
├── weights_layerN.csv    Human-readable weight dumps
├── biases_layerN.csv     Human-readable bias dumps
└── mitbih_*.csv,         MIT-BIH + PTBDB datasets (from Kaggle, not tracked)
    ptbdb_*.csv
```

## How to run it

### 1. Train the model

Open `neuralnet.ipynb` and run through it. It loads the MIT-BIH dataset, trains the 187 → 128 → 64 → 32 → 5 MLP, and dumps `saved_model/W{1..4}.npy` and `b{1..4}.npy`.

Dataset: [MIT-BIH Arrhythmia + PTBDB on Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat). Drop the CSVs into the project root.

### 2. Quantize and export weights

```bash
python generate_hex.py
```

This reads `saved_model/*.npy`, scales by `2^8`, clips to signed 16-bit, and writes:

```
weights/w1.hex, weights/b1.hex
weights/w2.hex, weights/b2.hex
weights/w3.hex, weights/b3.hex
weights/w4.hex, weights/b4.hex
test_ecg_beat.hex          ← one Normal-class beat for simulation
```

### 3. Simulate

Add all `*.v` files plus the generated `weights/` folder and `test_ecg_beat.hex` as sources in Vivado (weights and test beat as **simulation sources** so `$readmemh` can find them). Run `tb_nn_top.v` in xsim. You should see something like:

```
==============================================
  ECG Arrhythmia Classifier — Simulation
==============================================
Feeding 187 input samples...
All samples fed. Waiting for result...
----------------------------------------------
  Predicted class: 0
```

### 4. Deploy to Basys3

Synthesize `basys3_wrapper` (bottom of `nn_top.v`) as the top module. Constraints (excerpt):

```
# 100 MHz clock
set_property -dict { PACKAGE_PIN W5   IOSTANDARD LVCMOS33 } [get_ports clk]

# Center button = start
set_property -dict { PACKAGE_PIN U18  IOSTANDARD LVCMOS33 } [get_ports btnC]

# Switch 0 = reset
set_property -dict { PACKAGE_PIN V17  IOSTANDARD LVCMOS33 } [get_ports sw0]

# LEDs
set_property -dict { PACKAGE_PIN U16  IOSTANDARD LVCMOS33 } [get_ports { led[0] }]
# ... etc
```

Press the center button and read the predicted class off the low three LEDs.

## Design notes

- **Why sequential MAC.** A fully parallel implementation of even layer 1 alone needs 128 × 187 = 23,936 multipliers, which is nowhere close to fitting on an Artix-7. Sharing one MAC drops the DSP requirement to a single multiplier, at the cost of one clock per input per neuron. That's still ~3 kHz inference throughput — plenty for real-time ECG.
- **Why Q8.8.** Post-normalization activations after the first ReLU can be a few tens; Q8.8 covers up to ±128 with ~4×10⁻³ resolution, which was enough to keep classification accuracy close to the float model in my testing. Going to Q4.12 lost accuracy on some ventricular beats; Q10.6 wasted range.
- **Overflow handling.** The MAC accumulator is 32-bit and the shift-right happens per-product, not once at the end, so the accumulator won't overflow during a normal dot product. ReLU saturates on the way out to 16-bit if the accumulator does grow past representable range.
- **Bias handling.** Biases are added after the MAC loop finishes, not mixed into the accumulation, so their alignment is straightforward.

## What I'd change if I picked it back up

- Parallelize within a layer — even 4 or 8 MACs in parallel would cut latency proportionally with barely any DSP cost on newer boards.
- Stream input samples over UART instead of a hardcoded test ROM.
- Add a softmax stage so the output is a probability distribution instead of raw scores (argmax is fine for classification, but softmax makes it easier to reject low-confidence predictions).
- Move weights out of BRAM `initial` blocks into a proper `.coe` / `.mem` flow so re-training doesn't require re-synthesis.

## References

- Kachuee et al., *ECG Heartbeat Classification: A Deep Transferable Representation* — source of the MIT-BIH preprocessed dataset used here.
- Xilinx UG901 for `$readmemh` inference of BRAM.
