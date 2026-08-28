// ============================================================
// neuron.v — A Single Neuron (Sequential MAC)
// ------------------------------------------------------------
// This is the core hardware analog of one row in your Python
// weight matrix. It computes:
//
//   output = ReLU( sum(W[i] * X[i]) + bias )
//
// Because we only have one MAC unit, it processes inputs one
// per clock cycle. For a neuron with N_INPUTS=187, it takes
// 187 clock cycles to produce one output.
//
// Ports:
//   clk       — system clock
//   rst       — synchronous reset
//   start     — pulse high for one cycle to begin computation
//   weight_in — one weight value per clock (fed externally from ROM)
//   data_in   — one input value per clock (fed from input buffer)
//   bias      — bias term (added after MAC loop)
//   done      — goes high when output is valid
//   data_out  — the neuron's output (ReLU applied)
// ============================================================

module neuron #(
    parameter N_INPUTS   = 187,
    parameter DATA_WIDTH = 16,
    parameter ACC_WIDTH  = 32,
    parameter FRAC_BITS  = 8
)(
    input  wire                          clk,
    input  wire                          rst,
    input  wire                          start,
    input  wire signed [DATA_WIDTH-1:0]  weight_in,
    input  wire signed [DATA_WIDTH-1:0]  data_in,
    input  wire signed [DATA_WIDTH-1:0]  bias,
    output wire                          done,
    output wire signed [DATA_WIDTH-1:0]  data_out
);

    // ── State Machine ─────────────────────────────────────
    localparam IDLE    = 2'd0;
    localparam COMPUTE = 2'd1;
    localparam FINISH  = 2'd2;

    reg [1:0]  state;
    reg [$clog2(N_INPUTS):0] count;  // counts from 0 to N_INPUTS-1
    reg mac_enable;

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            state      <= IDLE;
            count      <= 0;
            mac_enable <= 0;
        end
        else begin
            case (state)
                IDLE: begin
                    mac_enable <= 0;
                    if (start) begin
                        state      <= COMPUTE;
                        count      <= 0;
                        mac_enable <= 1;
                    end
                end

                COMPUTE: begin
                    mac_enable <= 1;
                    if (count == N_INPUTS - 1) begin
                        state      <= FINISH;
                        mac_enable <= 0;
                    end
                    else begin
                        count <= count + 1;
                    end
                end

                FINISH: begin
                    // Output is valid this cycle, then return to IDLE
                    mac_enable <= 0;
                    state      <= IDLE;
                    count      <= 0;
                end

                default: state <= IDLE;
            endcase
        end
    end

    assign done = (state == FINISH);

    // ── MAC Unit Instance ─────────────────────────────────
    wire signed [ACC_WIDTH-1:0] accumulator;

    mac_unit #(
        .DATA_WIDTH(DATA_WIDTH),
        .FRAC_BITS (FRAC_BITS)
    ) mac (
        .clk        (clk),
        .rst        (rst | start),   // reset accumulator on each new computation
        .enable     (mac_enable),
        .weight     (weight_in),
        .data_in    (data_in),
        .accumulator(accumulator)
    );

    // ── Add Bias ─────────────────────────────────────────
    wire signed [ACC_WIDTH-1:0] acc_with_bias;
    assign acc_with_bias = accumulator + {{(ACC_WIDTH-DATA_WIDTH){bias[DATA_WIDTH-1]}}, bias};

    // ── ReLU Activation ──────────────────────────────────
    relu #(
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH (ACC_WIDTH)
    ) activation (
        .acc_in  (acc_with_bias),
        .data_out(data_out)
    );

endmodule
