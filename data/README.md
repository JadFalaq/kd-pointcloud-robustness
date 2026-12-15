# Data

Both files are already in this folder; nothing needs to be downloaded.

| file | what it is | size | MD5 |
|---|---|---|---|
| `nodulemnist3d.npz` | **NoduleMNIST3D**, 28×28×28, official MedMNIST file | 29.3 MB | `8755a7e9e05a4d9ce80a24c3e7a256f3` |
| `processed_clouds.npz` | the 1024-point clouds built from it (`python prepare_data.py`, unit-ball coordinates) | 9.6 MB | `2eadd0103f944c7f8876addf6279cb06` |

## Source

- **Official download (Zenodo, MedMNIST+ v3.0, DOI [10.5281/zenodo.10519652](https://doi.org/10.5281/zenodo.10519652)):**
  https://zenodo.org/records/10519652/files/nodulemnist3d.npz?download=1
  The MD5 above matches the Zenodo listing. MedMNIST states that Zenodo is its only official
  distribution link. Use the 28³ file `nodulemnist3d.npz`, not `nodulemnist3d_64.npz` (64³).
- Or with the `medmnist` package: `NoduleMNIST3D(split="train", download=True, root="data", size=28)`.
  `prepare_data.py` does this automatically if the file is missing.
- Contents: `{train,val,test}_images` (uint8, 1158 / 165 / 310 volumes of 28³) and
  `{train,val,test}_labels` (0 = benign, malignancy 1–2; 1 = malignant, malignancy 4–5;
  malignancy-3 nodules are excluded). Volumes are 1 mm isotropic crops centred on the nodule.

## License and citation

MedMNIST data is under **CC BY 4.0**, and it is **not intended for clinical use**. Cite both the
benchmark and its source:

- J. Yang, R. Shi, D. Wei, Z. Liu, L. Zhao, B. Ke, H. Pfister, B. Ni. *MedMNIST v2 — A
  large-scale lightweight benchmark for 2D and 3D biomedical image classification.* Scientific
  Data 10, 41 (2023). https://doi.org/10.1038/s41597-022-01721-8
- S. G. Armato III et al. *The Lung Image Database Consortium (LIDC) and Image Database Resource
  Initiative (IDRI): a completed reference database of lung nodules on CT scans.* Medical
  Physics 38(2), 915–931 (2011). https://doi.org/10.1118/1.3528204
