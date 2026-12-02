# FARP-Seg

FARP-Seg converts three-dimensional membrane prediction volumes into cell instance segmentations. It combines region filling, learned agglomeration, risk-aware repartitioning, fragment stitching, and morphological cleanup, with a Windows desktop application and a Linux command-line application.

The interface supports English and Chinese, synchronized prediction and segmentation views, and adjustable processing parameters. Inference runs locally on the CPU.

## Downloads

Download the packages from [GitHub Releases](https://github.com/FrankSamui/FARP-Seg/releases/latest) or [Gitee Releases](https://gitee.com/franksamui/FARP-Seg/releases).

### Windows

Run the Windows x86-64 installer, then open **FARP-Seg** from the Start menu. Python is included. The application starts in English; use the language selector to switch between **English** and **中文**.

For the multi-file installer, keep the setup executable and all accompanying `.bin` files in the same folder before running setup.

### Linux

The Linux x86-64 package provides file-based processing without a graphical interface. It requires glibc 2.35 or later, such as Ubuntu 22.04 or a compatible distribution. Python and the processing dependencies are included.

```bash
tar -xJf FARP-Seg-0.1.0-linux-x86_64.tar.xz
cd FARP-Seg-linux-x86_64
./farp-seg segment --sample --output cells.tif
```

Process a prediction volume:

```bash
./farp-seg segment --input prediction.tif --output cells.tif
```

Preprocessing is available as a separate command:

```bash
./farp-seg preprocess --input prediction.tif --output enhanced.npy
./farp-seg segment --input prediction.tif --preprocessed enhanced.npy --output cells.tif
```

Command-line messages default to English. Add `--language zh` to either command for Chinese messages. Use `./farp-seg segment --help` for the available parameters. Press **Ctrl+C** to stop a task.

## Run from source

Use Python 3.11. The desktop application has been tested on Windows.

From the repository root, install the dependencies:

```bash
python -m pip install -r software/requirements.txt
```

Start the application:

```bash
cd software
python app.py
```

On Windows, `software/start.bat` also starts the application.

## Models and example data

Model weights, calibration parameters, and morphology libraries are stored under `software/resources/models/`. The model collection contains three folds. The supplied example automatically selects its associated fold and recommended parameters.

```text
software/
├── app.py
├── requirements.txt
└── resources/
    ├── models/
    │   ├── a14_fold0.txt
    │   ├── a14_fold1.txt
    │   ├── a14_fold2.txt
    │   ├── manifest.json
    │   └── full/
    │       ├── assets.json
    │       ├── fold0/
    │       ├── fold1/
    │       └── fold2/
    └── sample/
        ├── 771_2x_prediction.tiff
        ├── 771_2x_prediction.json
        └── default.json
```

The example is **`1-I_1-II/771_2x`**, a prediction volume with dimensions **181 × 1016 × 1016** in Z × Y × X order. Its recommended configuration uses model fold 1, a merge threshold of 0.972, and XY sampling by a factor of 2.

## Quick start

1. Click **Select sample** and choose `771_2x`. To use your own data, click **Import folder** and select a folder containing prediction volumes.
2. Click **Run segmentation**. Recommended settings are applied automatically to the supplied example.
3. Inspect the result using instance colors, boundary overlay, or blended overlay. The prediction and segmentation views share the same slice, zoom, and pan.
4. Click **Export segmentation** to save the label volume.

During processing, the corresponding run button becomes **Cancel segmentation** or **Cancel preprocessing**. Cancelling stops the task and retains any previously completed result.

## Input

The input is a single-channel membrane prediction volume in **Z × Y × X** order. Supported formats are TIFF (`.tif`, `.tiff`), NumPy (`.npy`, `.npz`), and HDF5 (`.h5`, `.hdf5`). Two-dimensional inputs are treated as single-slice volumes.

Folders are scanned for available samples. A prediction file can also be dragged into the application. For HDF5 files with multiple candidate datasets, specify the dataset path in **Advanced settings**.

## Parameters and preprocessing

The main panel exposes two cleanup controls:

| Parameter | Default |
| --- | --- |
| Background cleanup strength | 0.10 |
| Edge cleanup strength | 6 |

Model selection, merge threshold, XY sampling, processing switches, and thread settings are available under **Advanced settings**. **Reset defaults** restores the recommended configuration.

Optional preprocessing enhances blurry or dim membrane predictions. It is disabled by default and runs as a separate step: load a sample, click **Run preprocessing**, then run segmentation using the preprocessed input. Its worker count is adjustable in **Advanced settings**.

Processing time and memory use depend on the volume dimensions and selected settings. A low-memory estimate produces a warning and processing continues; an allocation failure stops the task while keeping the application available.

## Output

The desktop application saves each segmentation run in a separate output directory. The Windows installation uses `%LOCALAPPDATA%\FARP-Seg\outputs`; running from source uses `software/outputs/`. The command-line application writes to the path specified by `--output`.

- `segment.npy`: the final instance label volume.
- `segment.json`: processing parameters, model information, and execution metadata.

Export supports TIFF, NumPy, and HDF5. Labels use unsigned 32-bit integers, with **0** representing background. Exported volumes retain the input dimensions; when XY sampling is enabled, labels are restored to the input grid using nearest-neighbor expansion. Each export includes a JSON metadata file.

## License

FARP-Seg is licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE).
