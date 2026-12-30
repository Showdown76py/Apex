# Third-party notices

## BeamNG.tech

BeamNG GmbH (2026). [BeamNG.tech](https://www.beamng.tech/),
version 0.41.0.0. Bremen, Germany.

This project uses BeamNG.tech for driving simulation and
[BeamNGpy](https://github.com/BeamNG/BeamNGpy) to communicate with it.
This citation follows [BeamNG's publication guidance](https://beamng.tech/research/)
with the [release used in the experiments](https://beamng.tech/blog/beamng-tech-041/).
The simulator, license key, level data and recordings are excluded from
the source distribution.

## Springbok and openpilot

[comma.ai](https://comma.ai/) developed Springbok, the full-size driving
model released with [openpilot 1.0](https://blog.comma.ai/1.0release/).
See the [model card](https://blog.comma.ai/1.0release-model-card/),
[original weights](https://huggingface.co/commaai/openpilot_driving_models/blob/579406b426fe1f98066f27a5463522ea980f9087/96459b27-133d-440c-9c50-3eb0f95bcb58/32768/big_driving_supercombo.onnx)
and [Apex integration notes](docs/springbok.md). Model weights and
locally converted graphs are separate downloads or build products.


The Springbok adapter, camera transforms and control calculations draw on
[openpilot v1.0](https://github.com/commaai/openpilot/tree/8773a6b3f7a92479638e2e97829a10d067f61e27).
The following [MIT notice](https://github.com/commaai/openpilot/blob/8773a6b3f7a92479638e2e97829a10d067f61e27/LICENSE)
applies to the openpilot portions of this project.

Copyright (c) 2018, Comma.ai, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
