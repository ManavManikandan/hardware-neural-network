// ============================================================
// activations.v — ReLU and Argmax
// ============================================================

// ------------------------------------------------------------
// relu.v
// ------------------------------------------------------------
// ReLU: output = max(0, x)
// If the accumulator is negative, clamp to 0.
// Output is truncated back to DATA_WIDTH after accumulation.
// ------------------------------------------------------------
module relu #(
    parameter DATA_WIDTH = 16,
    parameter ACC_WIDTH  = 32
)(
    input  wire signed [ACC_WIDTH-1:0]  acc_in,
    output wire signed [DATA_WIDTH-1:0] data_out
);
    // If negative → 0, else take upper DATA_WIDTH bits
    wire signed [ACC_WIDTH-1:0] relu_out;
    assign relu_out  = (acc_in[ACC_WIDTH-1]) ? 0 : acc_in;

    // Saturate: take bits [DATA_WIDTH+FRAC-1 : FRAC] — upper half after Q8.8
    // Since we already shifted in the MAC, just take the lower DATA_WIDTH bits
    assign data_out = relu_out[DATA_WIDTH-1:0];

endmodule


// ------------------------------------------------------------
// argmax.v
// ------------------------------------------------------------
// Takes 5 output scores (one per class) and returns the index
// of the highest — this is the network's classification.
// This is the hardware equivalent of numpy.argmax().
// ------------------------------------------------------------
module argmax #(
    parameter N_CLASSES  = 5,
    parameter DATA_WIDTH = 32    // accumulator width at output layer
)(
    input  wire signed [DATA_WIDTH-1:0] scores [0:N_CLASSES-1],
    output reg  [2:0]                   pred_class,   // 0–4
    output wire                         valid
);
    assign valid = 1'b1;

    integer i;
    reg signed [DATA_WIDTH-1:0] max_val;

    always @(*) begin
        max_val    = scores[0];
        pred_class = 0;
        for (i = 1; i < N_CLASSES; i = i + 1) begin
            if (scores[i] > max_val) begin
                max_val    = scores[i];
                pred_class = i[2:0];
            end
        end
    end

endmodule
