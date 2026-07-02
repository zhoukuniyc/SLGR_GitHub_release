# Data Layout

This repository includes only split CSV files. Raw ISIC images and official
challenge files are not redistributed.

Place the downloaded datasets as follows:

```text
data/raw/2019/
  ISIC_2019_Test_GroundTruth.csv
  ISIC_2019_Test_Metadata.csv
  training_input/
    ISIC_2019_Training_Input/
      *.jpg
  test_input/
    ISIC_2019_Test_Input/
      *.jpg

data/raw/2018/
  training_input/
    *.jpg
  ISIC2018_Task3_Test_Input/
    *.jpg
  ISIC2018_Task3_Test_GroundTruth/
    ISIC2018_Task3_Test_GroundTruth.csv
```

Included split files:

- `splits/isic2019_lesion_split_seed42.csv`: fixed ISIC 2019 training/validation split.
- `splits/isic2018_lesion_split_seed42.csv`: fixed ISIC 2018 Task
  3/HAM10000 benchmark helper split generated from the public training labels
  with a deterministic seed-42 stratified split.

The official-test labels are used only for final metric computation, not for
selecting graph parameters, optional BPF parameters, checkpoints, thresholds, or
seeds.

No exploratory extra-dataset files or outputs are included in this release.
