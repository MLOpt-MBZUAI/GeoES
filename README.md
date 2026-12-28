# GeoES

Code for **GeoES: Geometry-Aware (1+1)-ES for Black-Box Optimization with Intrinsic Dimension Guarantees** (NeurIPS 2026).

- [`geoes.py`](geoes.py): GeoES on the sphere and the Grassmann manifold
- [`pca/`](pca): sparse, smooth, and Grassmann PCA
- [`language_models/`](language_models): black-box tuning of RoBERTa-large

## PCA

```bash
pip install -r requirements.txt
python -m pca.sparse                                         # sparse PCA
python -m pca.sparse --sizes 500 --radius 0.25 0.5 1 2 inf   # truncation radius
python -m pca.smooth                                         # smooth sparse PCA
python -m pca.grassmann                                      # Grassmann PCA
```

## Language models

```bash
cd language_models
pip install -r requirements.txt
bash bbt_1p1.sh            # BBT, SST-2
bash deepbbt_1p1.sh        # BBTv2, SST-2
bash unilora_bbt_1p1.sh    # Uni-LoRA, MRPC
```

## Citation

```bibtex
@inproceedings{wu2026geoes,
  title     = {{GeoES}: Geometry-Aware (1+1)-{ES} for Black-Box Optimization with Intrinsic Dimension Guarantees},
  author    = {Wu, Zixu and Zhang, Hualin and Xu, Zhiqiang},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
