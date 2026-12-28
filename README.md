# TrackID3x3: A Dataset for 3x3 Basketball Player Tracking and Identification

This project provides 3x3 fixed camera footage and a baseline for extracting tracking data from them, and has been accepted for MMSports'25. The paper can be read [here](https://arxiv.org/html/2503.18282v2).


## TrackID3x3 dataset 

The dataset consists of three subsets: Indoor, captured by indoor fixed cameras; Outdoor, captured by outdoor fixed cameras; and Drone, captured by outdoor drone cameras.
The videos have bounding boxes of 6 on-court players for all frames and 10 pose keypoints of each player for some frames only.
The video files and some intermediate product of proposed baseline can be downloaded [here](https://drive.google.com/drive/folders/1aWqMwQKr5xKMjqms7-raYluSlxPsGvwX).

<!-- GIF EMBEDS START -->
![Indoor](videos/gif/Indoor.gif)
![Outdoor](videos/gif/Outdoor.gif)
![Drone](videos/gif/Drone.gif)
<!-- GIF EMBEDS END -->

## Track-ID task
This task is a simplified version of Game State Reconstruction and its objective is to extract player tracking data from fixed camera video. In 3x3, only the localization of the court is done manually in this task, the rest is done automatically, and the location and identification of 6 on-court players are extracted.

<!-- GIF EMBEDS START -->
![Indoor_minimap_drawn](videos/gif/Indoor_minimap_drawn.gif)
![Outdoor](videos/gif/Outdoor_minimap_drawn.gif)
<!-- GIF EMBEDS END -->

## Track-ID Baseline

### Installation & Setup

This repository incorporates the following three external projects with modifications.  
(Please refer to the README of each project for detailed configuration and usage.)

- [CAMELTrack](https://github.com/TrackingLaboratory/CAMELTrack)  
- [jersey-number-pipeline](https://github.com/mkoshkina/jersey-number-pipeline)  
- [BoT-SORT](https://github.com/NirAharon/BoT-SORT)  

---

**Step 1: Clone this repository**

```bash
git clone https://github.com/open-starlab/TrackID3x3.git
cd TrackID3x3
```


**Step 2: Setup of each sub-project**

*Recommendation: Create a separate Python 3.10 virtual environment for each sub-project.*

> [!WARNING]
> Some dependencies are pinned to older versions for reproducibility
> and may contain known security vulnerabilities.
> Use only trusted datasets and pretrained models.
> On shared systems, use private cache directories and restrict
> access to Ray services to trusted users.

- CAMELTrack: Please install the required libraries according to the corresponding README.
- jersey-number-pipeline: Follow the Outdoor inference instructions below.
- BoT-SORT: Please download the YOLOX weights from the [ByteTrack repository](https://github.com/FoundationVision/ByteTrack) and place them in the pretrained directory (the paper reports results using `bytetrack_x_mot17.pth.tar`).

#### Outdoor jersey number recognition

Install the [inference dependencies](jersey-number-pipeline/requirements.txt) from the repository root. The following procedure was tested on Linux with Python 3.10 and pip 23.0.1. Newer versions of pip may fail to build `chumpy`.

```bash
python3.10 -m venv .venv-jersey
source .venv-jersey/bin/activate
python -m pip install pip==23.0.1
python -m pip install -r jersey-number-pipeline/requirements.txt
python -m pip check
```

Follow the [model setup instructions](jersey-number-pipeline/README.md) to download the pretrained weights. The experiments reported in the paper used PARSeq and LegibilityClassifier weights trained on hockey data.

**Compatibility with centroids-reid**

When using the upstream version of `centroids-reid`, apply the following change to `modelling/bases.py` for compatibility with PyTorch Lightning 1.9.5.

```diff
-        self.hparams = AttributeDict(hparams)
-        self.save_hyperparameters(self.hparams)
+        self.save_hyperparameters(AttributeDict(hparams))
```

#### Optional: PARSeq hyperparameter tuning

Hyperparameter tuning is not required for inference.

Use a separate Python 3.10 environment because Ray 1.13 requires older versions of Click and Protobuf than the inference environment supports. The [tuning dependencies](jersey-number-pipeline/str/parseq/requirements/tune.txt) must be installed together with the core and training dependencies.

For GPU-based tuning, run the following commands from the repository root in a fresh shell:

```bash
python3.10 -m venv .venv-parseq-tune
source .venv-parseq-tune/bin/activate
python -m pip install pip==23.0.1

cd jersey-number-pipeline/str/parseq

# Switch from the CPU build of PyTorch 1.13.1 to the CUDA 11.7 build.
sed 's|cpu|cu117|' requirements/core.txt > requirements/core.cu117.txt

python -m pip install \
    -r requirements/core.cu117.txt \
    -r requirements/train.txt \
    -r requirements/tune.txt

python -m pip check
```

#### Reproducing earlier runs

The [previous source](https://github.com/open-starlab/TrackID3x3/tree/9822a3dde59fc80fbb5eaacd443e79e8b059d94e) and [dependency list](https://github.com/open-starlab/TrackID3x3/blob/9822a3dde59fc80fbb5eaacd443e79e8b059d94e/jersey-number-pipeline/requirements.txt) are preserved at `9822a3dd`. To inspect that revision alongside the current code, run `git worktree add --detach ../TrackID3x3-9822a3dd 9822a3dde59fc80fbb5eaacd443e79e8b059d94e` from the repository root.

The previous list contains conflicting pins and packages with known vulnerabilities. It does not verify the exact environment used for the paper. For historical comparisons, use an isolated environment with trusted inputs, the original weights and the same dataset split. Record the resolved package versions and CUDA version with your results.

### Execution 
- CAMELTrack:
  -  Execute run.sh in CAMELTrack directory
      - run.sh is for execution for multiple videos
      - By default, YOLOX built into BoT-SORT is used for person detection
      - The execution results at the baseline in the paper can be downloaded from [here](https://drive.google.com/drive/folders/1aWqMwQKr5xKMjqms7-raYluSlxPsGvwX).
- Rule-based Heuristic Methods:
  - Execute script/Indoor/rule-based_heuristic_methods.ipynb or script/Outdoor/rule-based_heuristic_methods.ipynb 
  - By default, processing is performed on output/CAMELTrack_outputs (i.e., those that can be downloaded from Google Drive).
- jersey-number-pipeline (Only Outdoor):
  - Execute run.sh in jersey-number-pipeline directory
  - Note that each tracklet's bbox cropped .png file must be organized into a directory for each video in jersey-number-pipeline/data/Outdoor/test/images. (e.g., jersey-number-pipeline/data/Outdoor/test/images/IMG_0104_1/track1/IMG_0104_1_frame1_track1_cropped.png).
    - You can crop using script/Outdoor/crop_images.py
  - The execution results (except .png files) in the paper can be downloaded from [here](https://drive.google.com/drive/folders/1aWqMwQKr5xKMjqms7-raYluSlxPsGvwX)
- Attributes Identification:
  - Indoor:
    - Just run script/Indoor/add_attributes_pred.ipynb
  - Outdoor:
    - First, run script/Outdoor/organization_torso_images.py to organize the images of the torso region.
    - Next, run script/Outdoor/calculate_color_hist.py to calculate the color histogram for each tracklet.
      - the .npy files containing the color histograms in the paper can be downloaded from [here](https://drive.google.com/drive/folders/1aWqMwQKr5xKMjqms7-raYluSlxPsGvwX)
    - Finally, use the calculated color histogram and final_results.json (output from jersey-number-pipeline) to run script/Outdoor/add_attributes.ipynb
- Calculation of TI-HOTA:
  - Just run script/compute_TI-HOTA.ipynb




## Citation

If you use this repository for your research or wish to refer to our contributions, please cite the following paper:

[**Analyzing coordinated group behavior through role-sharing: a pilot study in female 3-on-3 basketball with practical application**](https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2025.1513982/full)

[**Enhanced Multi-Object Tracking Using Pose-based Virtual Markers in 3x3 Basketball**](https://arxiv.org/abs/2412.06258)

[**TrackID3x3: A Dataset for 3x3 Basketball Player Tracking and Identification**](https://arxiv.org/abs/2503.18282)

```bibtex
@article{ichikawa2024analyzing,
  title={Analyzing coordinated group behavior through role-sharing: A pilot study in female 3-on-3 basketball with practical application},
  author={Ichikawa, Jun and Yamada, Masatoshi and Fujii, Keisuke},
  journal={Frontiers in Sports and Active Living},
  volume={7},
  pages={1513982},
  year={2024},
  publisher={Frontiers}
}
@article{yin2024enhanced,
  title={Enhanced Multi-Object Tracking Using Pose-based Virtual Markers in 3x3 Basketball},
  author={Yin, Li and Yeung, Calvin and Hu, Qingrui and Ichikawa, Jun and Azechi, Hirotsugu and Takahashi, Susumu and Fujii, Keisuke},
  journal={arXiv preprint arXiv:2412.06258},
  year={2024}
}
@article{yamada2025trackid3x3,
  title={TrackID3x3: A Dataset for 3x3 Basketball Player Tracking and Identification},
  author={Yamada, Kazuhiro and Yin, Li and Hu, Qingrui and Ding, Ning and Iwashita, Shunsuke and Ichikawa, Jun and Kotani, Kiwamu and Yeung, Calvin and Fujii, Keisuke},
  journal={arXiv preprint arXiv:2503.18282v2},
  year={2025}
}
```

## License

### Code

- Original TrackID3x3 code (all files outside the `BoT-SORT/`,
  `CAMELTrack/`, and `jersey-number-pipeline/` subdirectories) is
  licensed under the **Apache License, Version 2.0**.
  See [`LICENSE.md`](./LICENSE.md) for details.

- `BoT-SORT/` is based on the BoT-SORT repository and is distributed
  under the **MIT License**. See `BoT-SORT/LICENSE`.

- `CAMELTrack/` is based on the CAMELTrack repository and is distributed
  under the **Apache License 2.0**. See `CAMELTrack/LICENSE`.

- `jersey-number-pipeline/` is based on the jersey-number-pipeline
  repository and is distributed under the
  **Creative Commons Attribution-NonCommercial 3.0 Unported License**
  (CC BY-NC 3.0). See `jersey-number-pipeline/LICENSE` and the
  [original repository](https://github.com/mkoshkina/jersey-number-pipeline).

Please ensure that your use of this repository complies with these
third-party license terms (in particular, `jersey-number-pipeline/`
is restricted to non-commercial use).

## Dataset 
Unless otherwise stated, the TrackID3x3 dataset
(all videos, annotations and intermediate files provided via the
Google Drive link above) is licensed under the
**Creative Commons Attribution 4.0 International License (CC BY 4.0)**.



