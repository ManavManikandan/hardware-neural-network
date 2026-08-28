// ============================================================
// tb_nn_top.v — Testbench for the Neural Network
// ------------------------------------------------------------
// Run this in Vivado's simulator (xsim) to verify the network
// produces the correct output BEFORE putting it on the board.
//
// What it does:
//   1. Resets the design
//   2. Loads a test ECG beat (187 samples) from test_ecg_beat.hex
//   3. Feeds them into nn_top one per clock
//   4. Waits for pred_valid
//   5. Prints the predicted class to the console
// ============================================================

`timescale 1ns / 1ps

module tb_nn_top;

    // ── Parameters ───────────────────────────────────────
    parameter CLK_PERIOD = 10;   // 100 MHz → 10 ns period

    // ── DUT Signals ──────────────────────────────────────
    reg         clk;
    reg         rst;
    reg         start;
    reg  signed [15:0] sample_in;
    reg         sample_valid;
    wire [2:0]  pred_class;
    wire        pred_valid;

    // ── Test Beat Storage ─────────────────────────────────
    reg signed [15:0] test_beat [0:186];

    // ── Class Name Lookup (for display) ───────────────────
    // Verilog doesn't have string arrays easily, so we use
    // an integer and $display with a case statement.

    // ── Instantiate DUT ──────────────────────────────────
    nn_top #(
        .DATA_WIDTH(16),
        .ACC_WIDTH (32),
        .FRAC_BITS (8),
        .L0(187), .L1(128), .L2(64), .L3(32), .L4(5)
    ) dut (
        .clk         (clk),
        .rst         (rst),
        .start       (start),
        .sample_in   (sample_in),
        .sample_valid(sample_valid),
        .pred_class  (pred_class),
        .pred_valid  (pred_valid)
    );

    // ── Clock Generation ─────────────────────────────────
    initial clk = 0;
    always #(CLK_PERIOD/2) clk = ~clk;

    // ── Test Sequence ─────────────────────────────────────
    integer i;

    initial begin
        // Load test ECG beat from hex file
        $readmemh("test_ecg_beat.hex", test_beat);

        // ── Reset ─────────────────────────────────────────
        rst          = 1;
        start        = 0;
        sample_valid = 0;
        sample_in    = 0;
        repeat(5) @(posedge clk);
        rst = 0;
        @(posedge clk);

        $display("==============================================");
        $display("  ECG Arrhythmia Classifier — Simulation");
        $display("==============================================");
        $display("Feeding 187 input samples...");

        // ── Pulse start ───────────────────────────────────
        start = 1;
        @(posedge clk);
        start = 0;

        // ── Feed 187 samples, one per clock ───────────────
        for (i = 0; i < 187; i = i + 1) begin
            sample_in    = test_beat[i];
            sample_valid = 1;
            @(posedge clk);
        end
        sample_valid = 0;

        $display("All samples fed. Waiting for result...");

        // ── Wait for pred_valid ───────────────────────────
        wait(pred_valid == 1);
        @(posedge clk);

        $display("\n----------------------------------------------");
        $display("  Predicted class: %0d", pred_class);

        case (pred_class)
            3'd0: $display("  Result: NORMAL (N)");
            3'd1: $display("  Result: SUPRAVENTRICULAR (S)");
            3'd2: $display("  Result: VENTRICULAR PVC (V)");
            3'd3: $display("  Result: FUSION BEAT (F)");
            3'd4: $display("  Result: UNKNOWN (Q)");
            default: $display("  Result: INVALID");
        endcase
        $display("----------------------------------------------\n");

        // ── Run a second beat to test reuse ───────────────
        $display("Running second inference to test reuse...");
        @(posedge clk);

        start = 1;
        @(posedge clk);
        start = 0;

        for (i = 0; i < 187; i = i + 1) begin
            sample_in    = test_beat[i];
            sample_valid = 1;
            @(posedge clk);
        end
        sample_valid = 0;

        wait(pred_valid == 1);
        @(posedge clk);
        $display("Second inference class: %0d (should match first)", pred_class);

        $display("\nSimulation complete.");
        $finish;
    end

    // ── Timeout watchdog ──────────────────────────────────
    // Prevents simulation hanging if pred_valid never fires
    initial begin
        #(CLK_PERIOD * 100_000);
        $display("ERROR: Timeout — pred_valid never went high!");
        $finish;
    end

    // ── VCD Waveform Dump ─────────────────────────────────
    // Open the generated .vcd in GTKWave to see all signals
    initial begin
        $dumpfile("nn_sim.vcd");
        $dumpvars(0, tb_nn_top);
    end

endmodule
