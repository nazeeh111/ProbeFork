# Circuit sources and credits

The files in [rtl/](rtl/) are unmodified. Their original authors retain their rights. Both projects use the MIT license. These copies and any derived circuits retain the original notices. The Python adapter, experiment and checker are new ProbeFork software. The local [source pins](devices.py) check the exact bytes before analysis or simulation. The study never pulls RTL at run time.

## Alex Forencich

[Priority encoder](https://github.com/alexforencich/verilog-axis/blob/48ff7a7e2ef782cf778d47910cf85835c64b1bce/rtl/priority_encoder.v), verilog-axis revision `48ff7a7e2ef782cf778d47910cf85835c64b1bce`. Copyright 2014–2021 Alex Forencich. See the complete MIT notice at the top of the [local module](rtl/priority_encoder.v). We use `WIDTH=16` and `LSB_HIGH_PRIORITY=0`. The original priority encoder reports valid, the binary index and its one-hot encoding. We check all three even on the zero input.

## EvoApproxLib

[Library and project citation](https://github.com/ehw-fit/evoapproxlib/tree/ec28be83bfce1b8e8b92bd456be520d323a568b5), revision `ec28be83bfce1b8e8b92bd456be520d323a568b5`. Copyright 2018 EHW@FIT, Faculty of Information Technology, Brno University of Technology. See the [local MIT license](rtl/LICENSE.md) and its [upstream text](https://github.com/ehw-fit/evoapproxlib/blob/ec28be83bfce1b8e8b92bd456be520d323a568b5/LICENSE.md).

From each of the authors’ power versus mean absolute error Pareto tables we take the exact implementation and the fifth listed implementation, without the PDK45 suffix.

| Function | First | Fifth |
| --- | --- | --- |
| [Unsigned eight-bit sum](https://github.com/ehw-fit/evoapproxlib/blob/ec28be83bfce1b8e8b92bd456be520d323a568b5/adders/8_unsigned/pareto_pwr_mae/README.md) | [add8u_0FP](rtl/add8u_0FP.v) | [add8u_5HQ](rtl/add8u_5HQ.v) |
| [Unsigned eight-bit product](https://github.com/ehw-fit/evoapproxlib/blob/ec28be83bfce1b8e8b92bd456be520d323a568b5/multiplers/8x8_unsigned/pareto_pwr_mae/README.md) | [mul8u_1JFF](rtl/mul8u_1JFF.v) | [mul8u_2AC](rtl/mul8u_2AC.v) |

The circuit files request attribution to Vojtěch Mrázek, Radek Hrbáček, Zdeněk Vašíček and Lukáš Sekanina, [EvoApprox8b](https://doi.org/10.23919/DATE.2017.7926993), DATE 2017, and Vojtěch Mrázek, Zdeněk Vašíček and Radek Hrbáček, [Role of circuit representation in evolutionary design of energy-efficient approximate circuits](https://doi.org/10.1049/iet-cdt.2017.0188), IET Computers & Digital Techniques 2018.

The approximate designs deliberately change the arithmetic. The study regards their unmodified responses as healthy behavior. All circuits here are simulation inputs. No timing, power, physical fault rate or vendor endorsement is inferred.
