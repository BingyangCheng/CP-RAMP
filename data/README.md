# Real-data inputs

- **Guangzhou traffic.** Download `Data.zip` and place `tensor.mat` in `data/traffic/`. The loader expects the `tensor` or `ten_gt` variable with shape `214 × 61 × 144`. The evaluation uses nonzero entries. Dataset DOI 10.5281/zenodo.1205229. [Zenodo record](https://zenodo.org/records/1205229)
- **Image inpainting.** Use the `TestImages/` directory from the FBCP benchmark. The expected BMP names are `airplane`, `baboon`, `barbara`, `facade`, `house`, `peppers`, and `sailboat`. The default is `third_party/BCPF/TestImages/`. [FBCP benchmark repository](https://github.com/qbzhao/BCPF)
- **MovieLens 100K.** Extract `ml-100k.zip` under `data/` so that `data/ml-100k/u.data` exists. The script constructs the user–movie matrix directly from `u.data`. [GroupLens dataset listing](https://dev.grouplens.org/datasets/movielens/#older-datasets), [GroupLens download](https://files.grouplens.org/datasets/movielens/ml-100k.zip)

To use data stored elsewhere, pass a MAT file, image directory, or `u.data` file as the third argument to `run_real_data_benchmark`.
