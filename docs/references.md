# References

## Dataset
- WLASL: Li, Rodriguez Opazo, Yu, Li (2020), "Word-level Deep Sign Language Recognition from Video: A New Large-scale Dataset and Methods Comparison", WACV 2020. arXiv:1910.11006
- WLASL repository and start kit (video_downloader.py, preprocess.py, find_missing.py): https://github.com/dxli94/WLASL
- Terms of use: C-UDA (Computational Use of Data Agreement), linked in the WLASL README
- Processed copy with split files (nslt_100/300/1000/2000.json): https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed
- Hugging Face copy: https://huggingface.co/datasets/Voxel51/WLASL

## Tools
- MediaPipe Holistic Landmarker, Python API: https://ai.google.dev/edge/api/mediapipe/python/mp/tasks/vision/holistic_landmarker
- Legacy mp.solutions deprecated 1 March 2023: https://github.com/google-ai-edge/mediapipe/pull/6315
- mp.solutions missing in recent releases: https://github.com/google-ai-edge/mediapipe/issues/6261
- Holistic Landmarker has no GPU support in Python (2024 note, recheck): https://github.com/google-ai-edge/mediapipe/issues/5426

## Papers for the method
- Nam Pham, D., & Avramidis, E. (2025, September), "The Importance of Facial Features in Vision-based Sign Language Recognition: Eyes, Mouth or Full Face?" arXiv:2507.20884
- Medet Mukushev et. al, "Evaluation of Manual and Non-manual Components for Sign Language Recognition", LREC 2020. https://aclanthology.org/2020.lrec-1.745.pdf
- Pu, M., Lim, M. K., & Chong, C. Y. (2024, October). "Siformer: Feature-isolated Transformer for Efficient Skeleton-based Sign Language Recognition", arXiv:2503.20436
- Kvanchiani, K., Kraynov, R., Petrova, E., Surovcev, P., Nagaev, A., & Kapitanov, A. (2024). "Training Strategies for Isolated Sign Language Recognition", arXiv:2412.11553