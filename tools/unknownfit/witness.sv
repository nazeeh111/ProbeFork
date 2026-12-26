// Passive measurement fixture derived from train-00890, with a simulation testbench.
`timescale 1ns/1ps
module fixture(input wire [7:0] stimulus, input wire [5:0] fault_site,
               input wire stuck, output wire [47:0] w);
    assign w[7:0] = stimulus;
    assign w[8] = (fault_site == 6'd8) ? stuck : (w[4] | w[6]);
    assign w[9] = (fault_site == 6'd9) ? stuck : (w[8] | w[5]);
    assign w[10] = (fault_site == 6'd10) ? stuck : (w[8] | w[0]);
    assign w[11] = (fault_site == 6'd11) ? stuck : (w[8] & w[3]);
    assign w[12] = (fault_site == 6'd12) ? stuck : (w[11] | w[0]);
    assign w[13] = (fault_site == 6'd13) ? stuck : (w[5] ^ w[6]);
    assign w[14] = (fault_site == 6'd14) ? stuck : (w[8] & w[11]);
    assign w[15] = (fault_site == 6'd15) ? stuck : (w[14] & w[13]);
    assign w[16] = (fault_site == 6'd16) ? stuck : (w[15] ^ w[13]);
    assign w[17] = (fault_site == 6'd17) ? stuck : (w[11] ^ w[6]);
    assign w[18] = (fault_site == 6'd18) ? stuck : (w[17] ^ w[0]);
    assign w[19] = (fault_site == 6'd19) ? stuck : (w[1] ^ w[12]);
    assign w[20] = (fault_site == 6'd20) ? stuck : (w[19] | w[8]);
    assign w[21] = (fault_site == 6'd21) ? stuck : (w[9] & w[6]);
    assign w[22] = (fault_site == 6'd22) ? stuck : (w[21] & w[0]);
    assign w[23] = (fault_site == 6'd23) ? stuck : (w[11] ^ w[12]);
    assign w[24] = (fault_site == 6'd24) ? stuck : (w[23] & w[4]);
    assign w[25] = (fault_site == 6'd25) ? stuck : (w[13] | w[1]);
    assign w[26] = (fault_site == 6'd26) ? stuck : (w[25] | w[7]);
    assign w[27] = (fault_site == 6'd27) ? stuck : (w[1] ^ w[13]);
    assign w[28] = (fault_site == 6'd28) ? stuck : (w[27] & w[4]);
    assign w[29] = (fault_site == 6'd29) ? stuck : (w[4] | w[10]);
    assign w[30] = (fault_site == 6'd30) ? stuck : (w[29] ^ w[0]);
    assign w[31] = (fault_site == 6'd31) ? stuck : (w[9] | w[7]);
    assign w[32] = (fault_site == 6'd32) ? stuck : (w[31] & w[1]);
    assign w[33] = (fault_site == 6'd33) ? stuck : (w[2] | w[5]);
    assign w[34] = (fault_site == 6'd34) ? stuck : (w[33] & w[6]);
    assign w[35] = (fault_site == 6'd35) ? stuck : (w[32] ^ w[18]);
    assign w[36] = (fault_site == 6'd36) ? stuck : (w[26] ^ w[16]);
    assign w[37] = (fault_site == 6'd37) ? stuck : (w[28] ^ w[20]);
    assign w[38] = (fault_site == 6'd38) ? stuck : (w[35] ^ w[22]);
    assign w[39] = (fault_site == 6'd39) ? stuck : (w[30] ^ w[36]);
    assign w[40] = (fault_site == 6'd40) ? stuck : (w[39] ^ w[34]);
    assign w[41] = (fault_site == 6'd41) ? stuck : (w[38] ^ w[37]);
    assign w[42] = (fault_site == 6'd42) ? stuck : (w[40] ^ w[41]);
    assign w[43] = (fault_site == 6'd43) ? stuck : (w[42] ^ w[24]);
    // Readout logic. No connection back into the original gates.
    assign w[44] = (w[41] ^ w[43]);
    assign w[45] = (w[38] | w[44]);
    assign w[46] = (w[35] ^ w[45]);
    assign w[47] = (w[16] & w[46]);
endmodule

`ifndef SYNTHESIS
module verify;
    reg [7:0] stimulus;
    reg [5:0] site;
    reg stuck;
    wire [47:0] w;
    fixture dut(stimulus, site, stuck, w);

    task automatic probe(input [7:0] x, input [5:0] tap, input invert,
                         input [15:0] expected);
        reg [15:0] observed;
        integer i;
        begin
            stimulus = x;
            for (i = 0; i < 16; i = i+1) begin
                case (i)
                 0: {site, stuck} = {6'd36, 1'b0};
                 1: {site, stuck} = {6'd38, 1'b1};
                 2: {site, stuck} = {6'd9, 1'b1};
                 3: {site, stuck} = {6'd20, 1'b0};
                 4: {site, stuck} = {6'd16, 1'b0};
                 5: {site, stuck} = {6'd40, 1'b1};
                 6: {site, stuck} = {6'd41, 1'b1};
                 7: {site, stuck} = {6'd25, 1'b0};
                 8: {site, stuck} = {6'd10, 1'b0};
                 9: {site, stuck} = {6'd20, 1'b1};
                10: {site, stuck} = {6'd21, 1'b0};
                11: {site, stuck} = {6'd42, 1'b1};
                12: {site, stuck} = {6'd23, 1'b0};
                13: {site, stuck} = {6'd26, 1'b0};
                14: {site, stuck} = {6'd17, 1'b1};
                15: {site, stuck} = {6'd12, 1'b0};
                default: $fatal(1, "invalid specimen");
                endcase
                #1;
                observed[i] = w[tap] ^ invert;
            end
            if (observed !== expected)
                $fatal(1, "input %d wire %d observed %b expected %b",
                       x, tap, observed, expected);
            $display("%d %d %b %d", x, tap, invert, observed);
        end
    endtask

    initial begin
        // Six shared probes in test order, followed by the three choices at test 0.
        probe(8'd193, 6'd43, 1'b1, 16'd53895);
        probe(8'd247, 6'd43, 1'b1, 16'd48235);
        probe(8'd146, 6'd43, 1'b1, 16'd24617);
        probe(8'd112, 6'd43, 1'b0, 16'd2152);
        probe(8'd95, 6'd43, 1'b0, 16'd60649);
        probe(8'd93, 6'd43, 1'b0, 16'd60651);
        probe(8'd105, 6'd42, 1'b1, 16'd45813);
        probe(8'd82, 6'd42, 1'b1, 16'd55141);
        probe(8'd35, 6'd47, 1'b1, 16'd54877);
        $display("All nine probes matched for all sixteen specimens.");
        $finish;
    end
endmodule
`endif
