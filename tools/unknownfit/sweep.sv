// Observe every original wire, for all primary inputs and all 16 training faults.
`timescale 1ns/1ps
module sweep;
    reg [7:0] stimulus;
    wire [47:0] response [0:15];
    integer i, k;
    fixture f0(stimulus, 6'd36, 1'b0, response[0]);
    fixture f1(stimulus, 6'd38, 1'b1, response[1]);
    fixture f2(stimulus, 6'd9, 1'b1, response[2]);
    fixture f3(stimulus, 6'd20, 1'b0, response[3]);
    fixture f4(stimulus, 6'd16, 1'b0, response[4]);
    fixture f5(stimulus, 6'd40, 1'b1, response[5]);
    fixture f6(stimulus, 6'd41, 1'b1, response[6]);
    fixture f7(stimulus, 6'd25, 1'b0, response[7]);
    fixture f8(stimulus, 6'd10, 1'b0, response[8]);
    fixture f9(stimulus, 6'd20, 1'b1, response[9]);
    fixture f10(stimulus, 6'd21, 1'b0, response[10]);
    fixture f11(stimulus, 6'd42, 1'b1, response[11]);
    fixture f12(stimulus, 6'd23, 1'b0, response[12]);
    fixture f13(stimulus, 6'd26, 1'b0, response[13]);
    fixture f14(stimulus, 6'd17, 1'b1, response[14]);
    fixture f15(stimulus, 6'd12, 1'b0, response[15]);
    initial begin
        for (i=0; i<256; i=i+1) begin
            stimulus = i[7:0];
            #1;
            for (k=0; k<16; k=k+1)
                $display("%0d %0d %h", i, k, response[k][43:0]);
        end
    end
endmodule
