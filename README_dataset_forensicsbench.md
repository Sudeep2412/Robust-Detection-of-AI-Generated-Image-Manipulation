---
license: cc-by-4.0
language:
- en
tags:
- Forgery Detection
- Large Vision Language Models
size_categories:
- 10K<n<100K
extra_gated_prompt: "The Forensics-bench is provided strictly for non-commercial research and educational purposes only. You agree to not use the dataset to conduct experiments that cause harm to human subjects."
extra_gated_fields:
  Email: text
  Name: text
  Affiliation/Organization: text
  City: text
  Country: text
  Purpose Description: text
---

# Dataset Card for Forensics-Bench

<!-- - **Homepage:**  -->
- **Repository:** [https://github.com/Forensics-Bench/Forensics-Bench](https://github.com/Forensics-Bench/Forensics-Bench)
- **Paper:** [https://arxiv.org/pdf/2503.15024](https://arxiv.org/pdf/2503.15024)
- **Point of Contact:** [Jin Wang](mailto:wj0529@connect.hku.hk)

## Introduction
Recently, the rapid development of AIGC has significantly boosted the diversities of fake media spread in the Internet, posing unprecedented threats to social security, politics, law, and etc. To detect the ever-increasingly **diverse** malicious fake media in the new era of AIGC, recent studies have proposed to exploit Large Vision Language Models (LVLMs) to design **robust** forgery detectors due to their impressive performance on a **wide** range of multimodal tasks. However, it still lacks a comprehensive benchmark designed to comprehensively assess LVLMs' discerning capabilities on forgery media. To fill this gap, we present Forensics-Bench, a new forgery detection evaluation benchmark suite to assess LVLMs across massive forgery detection tasks, requiring comprehensive recognition, location and reasoning capabilities on diverse forgeries. Forensics-Bench comprises 63,292 meticulously curated multi-choice visual questions, covering 112 unique forgery detection types from 5 perspectives: forgery semantics, forgery modalities, forgery tasks, forgery types and forgery models. We conduct thorough evaluations on 22 open-sourced LVLMs and 3 proprietary models GPT-4o, Gemini 1.5 Pro, and Claude 3.5 Sonnet, highlighting the significant challenges of comprehensive forgery detection posed by Forensics-Bench. We anticipate that Forensics-Bench will motivate the community to advance the frontier of LVLMs, striving for all-around forgery detectors in the era of AIGC. 

## Evaluation
We recommend using the [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) for evaluating different large vision language models.

## Licensing Information
<a rel="license" href="http://creativecommons.org/licenses/by/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by/4.0/88x31.png" /></a><br />This work is licensed under a <a rel="license" href="http://creativecommons.org/licenses/by/4.0/">Creative Commons Attribution 4.0 International License</a>.

## Disclaimer
This dataset is intended primarily for research purposes. We strongly oppose any harmful use of the data or technology.

## Citation
```bib
@misc{wang2025forensicsbenchcomprehensiveforgerydetection,
      title={Forensics-Bench: A Comprehensive Forgery Detection Benchmark Suite for Large Vision Language Models}, 
      author={Jin Wang and Chenghui Lv and Xian Li and Shichao Dong and Huadong Li and kelu Yao and Chao Li and Wenqi Shao and Ping Luo},
      year={2025},
      eprint={2503.15024},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2503.15024}, 
}
```