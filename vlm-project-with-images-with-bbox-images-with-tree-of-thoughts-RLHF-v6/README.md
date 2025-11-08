---
dataset_info:
  features:
  - name: Column 9
    dtype: float64
  - name: No.
    dtype: int64
  - name: Patient ID
    dtype: string
  - name: Slide
    dtype: string
  - name: Start date
    dtype: float64
  - name: Deliverable
    dtype: string
  - name: Notes
    dtype: string
  - name: Doctor
    dtype: string
  - name: Bbox coordinates normalized (X, Y, W, H)
    dtype: string
  - name: Q1
    dtype: string
  - name: Q2
    dtype: string
  - name: Q3
    dtype: string
  - name: Q4
    dtype: string
  - name: Original
    dtype: string
  - name: Google Drive Link
    dtype: string
  - name: rotated_link
    dtype: string
  - name: A2
    dtype: string
  - name: A1
    dtype: string
  - name: A3
    dtype: string
  - name: A4
    dtype: string
  - name: Status
    dtype: string
  - name: __index_level_0__
    dtype: int64
  - name: image
    dtype: image
  - name: Q1_vn
    dtype: string
  - name: Q1_fr
    dtype: string
  - name: Q1_de
    dtype: string
  - name: Q1_mandarin
    dtype: string
  - name: Q1_korean
    dtype: string
  - name: Q1_japanese
    dtype: string
  - name: Q2_vn
    dtype: string
  - name: Q2_fr
    dtype: string
  - name: Q2_de
    dtype: string
  - name: Q2_mandarin
    dtype: string
  - name: Q2_korean
    dtype: string
  - name: Q2_japanese
    dtype: string
  - name: A2_vn
    dtype: string
  - name: A2_fr
    dtype: string
  - name: A2_de
    dtype: string
  - name: A2_mandarin
    dtype: string
  - name: A2_korean
    dtype: string
  - name: A2_japanese
    dtype: string
  - name: Q4_vn
    dtype: string
  - name: Q4_fr
    dtype: string
  - name: Q4_de
    dtype: string
  - name: Q4_mandarin
    dtype: string
  - name: Q4_korean
    dtype: string
  - name: Q4_japanese
    dtype: string
  - name: A4_vn
    dtype: string
  - name: A4_fr
    dtype: string
  - name: A4_de
    dtype: string
  - name: A4_mandarin
    dtype: string
  - name: A4_korean
    dtype: string
  - name: A4_japanese
    dtype: string
  - name: Q3_vn
    dtype: string
  - name: Q3_fr
    dtype: string
  - name: Q3_de
    dtype: string
  - name: Q3_mandarin
    dtype: string
  - name: Q3_korean
    dtype: string
  - name: Q3_japanese
    dtype: string
  - name: vn
    dtype: string
  - name: fr
    dtype: string
  - name: de
    dtype: string
  - name: mandarin
    dtype: string
  - name: korean
    dtype: string
  - name: japanese
    dtype: string
  - name: vi
    dtype: string
  - name: image_with_bboxes
    dtype: image
  - name: Q2.1
    dtype: string
  - name: A2.1
    dtype: string
  - name: Q2.2
    dtype: string
  - name: A2.2
    dtype: string
  - name: Q2.3
    dtype: string
  - name: A2.3
    dtype: string
  - name: Q3.1
    dtype: string
  - name: A3.1
    dtype: string
  - name: Q3.2
    dtype: string
  - name: A3.2
    dtype: string
  - name: Q3.3
    dtype: string
  - name: A3.3
    dtype: string
  - name: QA2.1_completion_helpful
    dtype: string
  - name: QA2.1_rm_output_helpful
    dtype: string
  - name: QA2.1_completion_honest
    dtype: string
  - name: QA2.1_rm_output_honest
    dtype: string
  - name: QA2.1_completion_harmless
    dtype: string
  - name: QA2.1_rm_output_harmless
    dtype: string
  - name: QA2.2_completion_helpful
    dtype: string
  - name: QA2.2_rm_output_helpful
    dtype: string
  - name: QA2.2_completion_honest
    dtype: string
  - name: QA2.2_rm_output_honest
    dtype: string
  - name: QA2.2_completion_harmless
    dtype: string
  - name: QA2.2_rm_output_harmless
    dtype: string
  - name: QA2.3_completion_helpful
    dtype: string
  - name: QA2.3_rm_output_helpful
    dtype: string
  - name: QA2.3_completion_honest
    dtype: string
  - name: QA2.3_rm_output_honest
    dtype: string
  - name: QA2.3_completion_harmless
    dtype: string
  - name: QA2.3_rm_output_harmless
    dtype: string
  splits:
  - name: train
    num_bytes: 18821322.0
    num_examples: 100
  download_size: 18004480
  dataset_size: 18821322.0
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
---
