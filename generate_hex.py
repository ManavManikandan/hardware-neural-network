# ============================================================
# generate_hex.py — Convert trained weights to Verilog hex
# ------------------------------------------------------------
# Run this AFTER training your Python model.
# It reads the saved_model/ .npy files and writes .hex files
# that Verilog $readmemh() can load directly.
#
# Output files go into a weights/ folder.
#   weights/w1.hex, weights/b1.hex
#   weights/w2.hex, weights/b2.hex
#   weights/w3.hex, weights/b3.hex
#   weights/w4.hex, weights/b4.hex
#
# Also generates one test ECG beat as test_ecg_beat.hex
# ============================================================

import numpy as np
import pandas as pd
import os

os.makedirs('weights', exist_ok=True)

SCALE     = 2 ** 8   # Q8.8 — must match your Python training export
N_LAYERS  = 4

# ── Load trained weights ─────────────────────────────────────
layer_sizes = list(np.load('saved_model/layer_sizes.npy'))
print(f"Network architecture: {layer_sizes}")

def to_hex16(arr_2d):
    """
    Convert a 2D float weight matrix to a flat list of signed 16-bit hex strings.
    Verilog $readmemh expects one value per line, MSB first, no 0x prefix.
    Negative numbers are stored as two's complement.
    """
    flat = arr_2d.flatten()
    fixed = np.round(flat * SCALE).astype(np.int32)

    # Clamp to signed 16-bit range
    fixed = np.clip(fixed, -32768, 32767)

    lines = []
    for val in fixed:
        # Convert to unsigned 16-bit two's complement
        uval = int(val) & 0xFFFF
        lines.append(f"{uval:04X}")
    return lines

def save_hex(filename, lines):
    with open(filename, 'w') as f:
        f.write('\n'.join(lines))
    print(f"  Wrote {filename}  ({len(lines)} values)")

# ── Export each layer ────────────────────────────────────────
for i in range(N_LAYERS):
    W = np.load(f'saved_model/W{i+1}.npy')
    b = np.load(f'saved_model/b{i+1}.npy').flatten()

    print(f"\nLayer {i+1}: W{W.shape}  b{b.shape}")

    w_hex = to_hex16(W)
    b_hex = to_hex16(b.reshape(1, -1))

    save_hex(f'weights/w{i+1}.hex', w_hex)
    save_hex(f'weights/b{i+1}.hex', b_hex)

    # Sanity check: print weight range
    W_fixed = np.round(W.flatten() * SCALE).clip(-32768, 32767).astype(int)
    print(f"  Weight range: [{W_fixed.min()}, {W_fixed.max()}]")

# ── Export one test ECG beat ──────────────────────────────────
print("\nGenerating test ECG beat...")

test_df = pd.read_csv('mitbih_test.csv', header=None)
X_test  = test_df.iloc[:, :187].values
y_test  = test_df.iloc[:, 187].values.astype(int)

# Grab the first normal beat (class 0) as the test input
idx        = np.where(y_test == 0)[0][0]
test_beat  = X_test[idx]  # 187 float values in [0, 1]

# Convert to Q8.8 fixed point
beat_fixed = np.round(test_beat * SCALE).clip(0, 65535).astype(int)
beat_hex   = [f"{int(v):04X}" for v in beat_fixed]

save_hex('test_ecg_beat.hex', beat_hex)
print(f"  Test beat true label: {y_test[idx]} (Normal)")
print(f"  Sample range: [{beat_fixed.min()}, {beat_fixed.max()}]")

print("\n✓ Done! All hex files written.")
print("  Place the weights/ folder and test_ecg_beat.hex next to your Verilog files.")
print("  In Vivado, add them as simulation sources so $readmemh() can find them.")
