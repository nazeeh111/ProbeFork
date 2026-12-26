"""Generate and check the standalone SystemVerilog fixture from train-00890."""

import argparse
import json
from pathlib import Path

from . import require
from .witness import systems


def netlist():
    systems_a, systems_b = systems()
    raw = json.loads(Path(__file__).with_name("witness.json").read_bytes())
    base = systems_a["base"]
    signs = {"and": "&", "or": "|", "xor": "^"}
    lines = [
        "// Passive measurement fixture derived from train-00890, with a simulation testbench.",
        "\x60timescale 1ns/1ps",
        "module fixture(input wire [7:0] stimulus, input wire [5:0] fault_site,",
        "               input wire stuck, output wire [47:0] w);",
        "    assign w[7:0] = stimulus;",
    ]
    for j, (op, u, v) in enumerate(base["apparatus"]["gates"], 8):
        if j == 44:
            lines.append("    // Readout logic. No connection back into the original gates.")
        expr = f"(w[{u}] {signs[op]} w[{v}])"
        if j < 44:
            expr = f"(fault_site == 6'd{j}) ? stuck : {expr}"
        lines.append(f"    assign w[{j}] = {expr};")
    lines.extend([
        "endmodule", "",
        "\x60ifndef SYNTHESIS",
        "module verify;",
        "    reg [7:0] stimulus;",
        "    reg [5:0] site;",
        "    reg stuck;",
        "    wire [47:0] w;",
        "    fixture dut(stimulus, site, stuck, w);",
        "",
        "    task automatic probe(input [7:0] x, input [5:0] tap, input invert,",
        "                         input [15:0] expected);",
        "        reg [15:0] observed;",
        "        integer i;",
        "        begin",
        "            stimulus = x;",
        "            for (i = 0; i < 16; i = i+1) begin",
        "                case (i)",
    ])
    for k, fault in enumerate(base["hypotheses"]):
        site = fault["site"]
        val = fault["stuck"]
        lines.append(f"                {k:2d}: {{site, stuck}} = {{6'd{site}, 1'b{val}}};")
    lines.extend([
        "                default: $fatal(1, \"invalid specimen\");",
        "                endcase",
        "                #1;",
        "                observed[i] = w[tap] ^ invert;",
        "            end",
        "            if (observed !== expected)",
        "                $fatal(1, \"input %d wire %d observed %b expected %b\",",
        "                       x, tap, observed, expected);",
        "            $display(\"%d %d %b %d\", x, tap, invert, observed);",
        "        end",
        "    endtask", "",
        "    initial begin",
        "        // Six shared probes in test order, followed by the three choices at test 0.",
    ])
    common = list(zip(base["probes"], base["invert"], strict=True))
    settings = [systems_a["arms"]["left"], systems_a["arms"]["right"],
                systems_b["arms"]["right"]]
    expected = [*raw["left"][1:], raw["left"][0],
                raw["right_original"][0], raw["right_alternate"][0]]
    for (probe, invert), word in zip(common+settings, expected, strict=True):
        x, w = probe["vector"], probe["wire"]
        lines.append(f"        probe(8'd{x}, 6'd{w}, 1'b{invert}, 16'd{word});")
    lines.extend([
        "        $display(\"All nine probes matched for all sixteen specimens.\");",
        "        $finish;",
        "    end",
        "endmodule",
        "\x60endif",
    ])
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true")
    args = parser.parse_args()
    text = netlist()
    if not args.emit:
        require(Path(__file__).with_name("witness.sv").read_text() == text, "fixture changed")
    print(text, end="")
