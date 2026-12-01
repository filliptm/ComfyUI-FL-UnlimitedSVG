# Third-party notices

`modules/encoder.py` and `modules/decoder.py` reimplement the Unlimited-SVG model code from
[baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG) and its Hugging Face repository
(MIT, Copyright (c) 2026 Baidu): the DeepSeek-OCR DeepEncoder (SAM ViT-B + CLIP-L, `deepencoder.py`)
and the DeepSeek-V2 MoE language model (`modeling_deepseekv2.py`, `modeling_unlimitedsvg.py`).
That code is itself derived from [DeepSeek-OCR](https://github.com/deepseek-ai/DeepSeek-OCR)
(MIT, Copyright (c) 2025 DeepSeek) and [DeepSeek-V2](https://github.com/deepseek-ai/DeepSeek-V2) (MIT code licence, Copyright (c) 2023 DeepSeek).
The CLIP-L vision tower follows [OpenAI CLIP](https://github.com/openai/CLIP) (MIT, Copyright (c) 2021 OpenAI).
The SAM image encoder parts derive from [Segment Anything](https://github.com/facebookresearch/segment-anything)
and [detectron2](https://github.com/facebookresearch/detectron2) (Apache-2.0, Copyright (c) Meta Platforms, Inc.).
The preprocessing and SVG extraction follow upstream `infer_hf.py`.

The model weights and tokenizer are downloaded from [baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG)
(MIT, Copyright (c) 2026 Baidu) at a pinned revision. They are not redistributed in this repository.

SVG rasterising uses [resvg](https://github.com/linebender/resvg) through [resvg-py](https://pypi.org/project/resvg-py/) (Apache-2.0 / MIT).

## Unlimited-SVG licence

MIT License

Copyright (c) 2026 Baidu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
