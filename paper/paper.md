---
title: 'DeepForest 2.0: Airborne object detection and classification for ecologists'
tags:
  - Python
  - ecology
  - remote sensing
  - deep learning
  - object detection
authors:
  - name: Ben G. Weinstein
    orcid: 0000-0002-2176-7935
    corresponding: true
    equal-contrib: false
    affiliation: "1"
  - name: Henry Senyondo
    orcid: 0000-0001-7105-5808
    affiliation: "1"
  - name: Josh Veitch-Michaelis
    orcid: 0000-0003-2780-7843
    affiliation: "1"
  - name: Om Doiphode
    orcid: 0009-0007-2592-7370
    affiliation: "2"
  - name: Muhammed Magdy
    orcid: 0009-0009-6167-7246
    affiliation: "3"
  - name: Dingyi Fang
    orcid: 0009-0006-8532-5024
    affiliation: "4"
  - name: Vicky Sharma
    orcid: 0009-0002-4463-0269
    affiliation: "5"
  - name: Abhishek Dimri
    orcid: 0009-0005-0796-3250
    affiliation: "6"
  - name: Samia Haque Tisha
    orcid: 0009-0008-3035-3006
    affiliation: "7"
  - name: Nakshatra Piplad
    orcid: 0009-0001-8594-8196
    affiliation: "8"
  - name: Ritesh Chowdhry
    orcid: 0009-0001-5605-2075
    affiliation: "1"
  - name: Muhammad Saqlain
    orcid: 0009-0003-2941-3351
    affiliation: 9
  - name: Rhydham Singla
    orcid: 0009-0004-8929-7011
    affiliation: 10
  - name: Ethan P. White
    orcid: 0000-0001-6728-7745
    affiliation: "1"
affiliations:
  - name: University of Florida, United States
    index: 1
    ror: "02y3ad647"
  - name: Veermata Jijabai Technological Institute (VJTI), India
    index: 2
  - name: Independent Researcher, Egypt
    index: 3
  - name: Columbia University in the City of New York, United States
    index: 4
    ror: "00hj8s172"
  - name: Department of Mathematics, Shaheed Bhagat Singh College, University of Delhi, India
    index: 5
  - name: DIT University, Dehradun, India
    index: 6
  - name: InfinitiBit
    index: 7
  - name: Indian Institute of Technology Kharagpur, India
    index: 8
  - name: University of Education, Lahore, Pakistan
    index: 9
  - name: National Institute of Technology Hamirpur, India
    index: 10
date: 6 October 2026
bibliography: paper.bib
---

# Summary

DeepForest is an open-source Python package for airborne object detection and classification with a focus on domain models for ecology. First published in 2019 [@weinstein2019individual; @weinstein2020deepforest], DeepForest provides backbone models for fine-tuning, as well as workflows for scalable object detection and prediction using deep learning neural networks. We introduce DeepForest 2.0, which leverages PyTorch Lightning and HuggingFace to connect ecological models with reproducible workflows for prediction and evaluation. DeepForest 2.0 can handle point, polygon, and box annotation geometries, visualize inferences, and mosaic large image files common in airborne remote sensing. Evaluation scores connect common use cases in ecological object detection and classification, and simple-to-use visualizations connect training and validation loss curves during fine-tuning. DeepForest is open and extendable, with a simple protocol for adding new models and contributing to airborne remote sensing.

# Statement of need

The state of ecological remote sensing for airborne object detection and classification is largely scattered, with limited ability to reproduce models due to the hyperparameters of data loaders and augmentations, the location of model weights in closed archives, and a lack of transparency in evaluation routines. DeepForest 2.0 extends 1.0 into common ecological tasks while retaining the core philosophy of being simple, modular, and making few assumptions about data structure or use case. We have updated the most popular models to be more robust, more accurate and to increase generalization across acquisition conditions (\autoref{fig:models}).

# State of the field

There is not a comparable package for ecological use cases for airborne object detection. The closest partner package is TorchGeo, focused largely on semantic segmentation, satellite models, and an overall more research-oriented technical audience. DeepForest is designed for a more novice user and removes many of the barriers to use for non-computer-vision experts. Version 1.0 of DeepForest was published in 2019, and the DeepForest Python package has since been downloaded over 100,000 times, with many contributors, use cases, published articles, and contributed models. When DeepForest 1.0 was published, it contained a single trained model, a single box geometry, no object classification tool, and was mostly custom code written in TensorFlow. DeepForest 2.0 broadens the number of geometries, adds visualizations, config management using Hydra, and scalable multi-GPU models connecting PyTorch and HuggingFace for model curation.

<!-- TODO: add citations for TorchGeo, Hydra, PyTorch Lightning, HuggingFace and supervision to paper.bib and cite them here and in Software design. -->

# Software design

DeepForest is built within the GitHub Python package organizational structure. There is rigorous CI on each pull request and a clear AI contribution policy. Each pull request is reviewed by a human, and we carefully curate models for generality rather than redesign annotation tools, visualizations, or backend architectures. We leverage the existing open-source Python stack, including PyTorch Lightning, Roboflow's supervision package, and other common tools for machine learning.

# Research impact statement

DeepForest has 775 stars and 264 forks, and the original release paper has been cited over 130 times. While download counts are difficult to parse, the PyPI stats API shows an average of roughly 100 downloads per day without mirrors. DeepForest has been incorporated into major third-party tools, such as ArcGIS and QGIS, included in teaching and workshop seminars, and used in research articles in ecology, computer science and urban planning. Hugging Face keeps a 30-day window of downloads, with the tree detection model downloaded more than 100,000 times and the bird model more than 1,000 times.

DeepForest 2.0 has a growing number of prebuilt models hosted on Hugging Face (\autoref{models}).

: Prebuilt models in the [weecology Hugging Face organization](https://huggingface.co/weecology) that can be used in DeepForest. P = precision, R = recall. Scores come from different test sets and are not comparable between rows. []{label="models"}

| Model (`weecology/`) | Use case | Evaluated performance |
|:---------------------------|:-----------------------------------|:-----------------------------------|
| [`deepforest-tree`](https://huggingface.co/weecology/deepforest-tree) | Tree crown detection (boxes) | R 0.73, P 0.81, F1 0.77; MillionTrees within-distribution test, IoU 0.4 (previous release F1 0.50) |
| [`deepforest-bird`](https://huggingface.co/weecology/deepforest-bird) | General bird detection [@weinstein2022general] | F1 0.87 on 150 held-out Everglades drone photos (previous release 0.76 at its best patch size); AP 0.79 in-domain, 0.66 Deepwater Horizon |
| [`everglades-bird-species-detector`](https://huggingface.co/weecology/everglades-bird-species-detector) | Detection and species ID of Everglades wading birds (7 classes) | R 0.86, P 0.84 for all birds; species F1 0.75--0.97, except Snowy Egret (not detected) [@white2025wading] |
| [`deepforest-livestock`](https://huggingface.co/weecology/deepforest-livestock) | Cattle and other livestock detection | R 0.94, P 0.86; held-out images ([notebook](https://95199651-9e81-4cae-a3a7-66398a9a5f62.netlify.app/notebook)) |
| [`deepforest-marine-biodiversity`](https://huggingface.co/weecology/deepforest-marine-biodiversity) | Animals in offshore aerial surveys (seabirds, marine mammals, sea turtles; detection only) | R 0.58, P 0.87 at score 0.70; at least one animal found in 94% of occupied frames; two held-out flights |
| [`cropmodel-deadtrees`](https://huggingface.co/weecology/cropmodel-deadtrees) | Alive/dead classification of tree crowns | Dead-class F1 0.85 (NEON), 0.93 (deadtrees.earth) |
| [`cropmodel-tree-species`](https://huggingface.co/weecology/cropmodel-tree-species) | Tree species classification (148 classes) | Accuracy 0.39, macro F1 0.23; NEON |
| [`cropmodel-tree-genus`](https://huggingface.co/weecology/cropmodel-tree-genus) | Tree genus classification (54 classes) | Accuracy 0.44, macro F1 0.25; NEON |

Both default detectors were retrained for DeepForest 2.0 (\autoref{fig:models}).

![F1 of the previous and new releases of the two most common airborne biodiversity detectors. (a) `deepforest-tree`, improved using the recently released MillionTrees TreeBoxes datasets [@weinstein2026milliontrees]. The new model improves both on fine-tuning and zero-shot performance. F1 is shown at IoU 0.4 between predicted and ground truth boxes. (b) `deepforest-bird`, retrained with a DINOv3 ViT-L backbone from existing and new data sources including Wilson et al. 2025 (TODO: add to paper.bib). The model is both more accurate and more robust to object size, as shown by more consistent performance across patch sizes. The previous version showed strong focal view sensitivity. The evaluation dataset was 150 held-out 2026 drone photos of Everglades wading birds (16,769 birds), stratified by `predict_tile` patch size.](model_improvements.png){#fig:models width="100%"}

# AI usage disclosure

DeepForest has adopted an AI policy that allows contributors to generate putative pull requests with AI tools; each such pull request must be taken over by a human contributor and then reviewed by a second human to enforce consistency, conciseness and robustness. In preparing this paper, the authors used Claude (Anthropic) to compile the table of prebuilt models from the Hugging Face model cards and published evaluations, and to design the aesthetics and layout of \autoref{fig:models} and write the code that draws it (`make_model_figure.py`). The underlying model training and evaluation, and the numbers shown, come from the authors' experiments. The authors checked every value in the table and figure against its source, reviewed and edited all AI-assisted text and code, and made all design decisions.

# Acknowledgements

The extension of DeepForest to 2.0 was supported by the World Resources Institute and its donors the Bezos Earth Fund and The Audacious Project. DeepForest 1.0 was supported by the Gordon and Betty Moore Foundation's Data-Driven Discovery Initiative through grant GBMF4563 to E.P. White and by the National Science Foundation through grant 1926542 to E.P. White, S.A. Bohlman, A. Zare, D.Z. Wang and A. Singh.

# References
