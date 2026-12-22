# Real-photo sample — provenance and license

The 81 grayscale images in this directory are derived (grayscale,
resized to 96×96, ASCII PGM) from natural photographs in the
**Grocery Store Dataset**:

> M. Klasson, C. Zhang, H. Kjellström, "A Hierarchical Grocery Store
> Image Dataset with Visual and Semantic Labels," IEEE Winter
> Conference on Applications of Computer Vision (WACV), 2019.
> Source: https://github.com/marcusklasson/GroceryStoreDataset

Selection: the first image (sorted by path) of each of the 81
fine-grained classes in the dataset's own test split — see
`manifest.json` for per-image source paths and SHA-256 of the
original JPEGs. Regenerate with `eval/build_real_sample.py`.
The dataset's downloaded "iconic" product images are not used.

The source repository is MIT-licensed; its notice is reproduced
below as required.

---

MIT License

Copyright (c) 2019 Marcus Klasson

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
