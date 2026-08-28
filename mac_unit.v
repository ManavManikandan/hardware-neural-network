// ============================================================
// mac_unit.v — Multiply-Accumulate Unit
// ------------------------------------------------------------
// Computes: accumulator += (weight * input) >> FRAC_BITS
//
// Fixed-point format: Q8.8
//   - 16-bit signed values
//   - 8 integer bits, 8 fractional bits
//   - SCALE = 256 (matches Python export: weights * 2^8)
//
// Usage: one MAC unit is reused for every input in a neuron,
// clocked once per input. After N clocks, acc holds the dot
// product of the weight vector and input vector.
// ============================================================

module mac_unit #(
    parameter DATA_WIDTH = 16,   // width of input and weight
    parameter FRAC_BITS  = 8     // fractional bits (Q8.8 → 8)
)(
    input  wire                      clk,
    input  wire                      rst,
    input  wire                      enable,     // pulse high to load a new product
    input  wire signed [DATA_WIDTH-1:0] weight,
    input  wire signed [DATA_WIDTH-1:0] data_in,
    output reg  signed [2*DATA_WIDTH-1:0] accumulator
);

    // Product is 32 bits wide (16 × 16)
    wire signed [2*DATA_WIDTH-1:0] product;
    assign product = weight * data_in;

    always @(posedge clk or posedge rst) begin
        if (rst)
            accumulator <= 0;
        else if (enable)
            // Shift right to remove fractional component after multiply
            accumulator <= accumulator + (product >>> FRAC_BITS);
    end

endmodule
