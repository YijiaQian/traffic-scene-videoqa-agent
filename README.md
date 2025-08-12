# Traffic-Scene VideoQA Agent

A modular **Vision-Language Model (VLM)**-based agent for **traffic-scene video question answering** (VideoQA) on the **TUMTraffic-VideoQA** benchmark, combining a lightweight LLM planner with specialized perception and reasoning tools.

---

## 📖 Overview

This project addresses the challenge of answering complex questions about traffic-scene videos with **spatio-temporal grounding** and **object-level reasoning**.

It is **heavily modified** from the open-source [VideoMind](https://github.com/yeliudev/VideoMind) repository, with significant architectural and component-level changes to better handle tuple-based questions, improve spatio-temporal grounding, and enhance object-centric description quality.

We propose a **2B-parameter modular agent**:
- **Planner**: `GPT-4o-mini` generates a structured tool plan.
- **Perception/Reasoning**: Unified `Qwen2-VL (2B)` backbone with role-specific LoRA adapters.
- **Specialized Tools**: MemoryBank, Localizer, ObjectCrop, Grounder, Verifier, CreateAnnotatedClip, and Answerer.

**Highlights**
- **+11.56** improvement over Qwen2-VL (2B) overall (55.47 vs. 43.91).
- Up to **48.3% reduction** in spatio-temporal grounding error with Localizer.
- ObjectCrop boosts BLEU-4, ROUGE_L, CIDEr by **7.20×**, **5.53×**, and **6.81×**.

---

## 🏗 Architecture

![Overall Architecture](docs/images/architecture.png)  
*Figure 1: Overall architecture of the Traffic-Scene VideoQA Agent.*

```
video → YOLOv11 + BoT-SORT → MemoryBank
question → GPT-4o-mini (planner) → Toolchain:
  - Non-tuple: Grounder → Verifier → Answerer
  - Tuple: MemoryBank → Localizer / ObjectCrop → Answerer
final answer → GPT-4o-mini formatting
```

---

## 🚀 Features
- **Tuple-based object tracking** with YOLOv11 + BoT-SORT.
- **MemoryBank** for object-centric video retrieval.
- **Localizer** for precise first/last appearance detection.
- **ObjectCrop** for best-view object image extraction.
- Modular toolchain with **transparent, debuggable execution**.

---

## 📂 Dataset

This project uses the **TUMTraffic-VideoQA** dataset, designed for unified spatio-temporal reasoning in complex traffic scenes.

**Official Dev-Kit Repository**:  
🔗 [TUM Traffic Dataset Development Kit](https://github.com/tum-traffic-dataset/tum-traffic-dataset-dev-kit)

The dev-kit provides:
- Dataset loaders
- Visualization tools
- Data converters (OpenLABEL ↔ YOLO/KITTI/nuScenes formats)
- Evaluation scripts

---

## 📊 Results

### Overall Performance
![Overall Performance](docs/images/general.png)

### Spatio-Temporal Grounding
![Spatio-Temporal Grounding](docs/images/spatial_tempro.png)

### Referred Object Captioning
![Referred Object Captioning](docs/images/object_description.png)

**Ablation – Localizer:** –48.3% ST grounding error  
**Ablation – ObjectCrop:** +7.20× BLEU-4, +5.53× ROUGE_L, +6.81× CIDEr

### Qualitative Analysis

![Spatio-temporal Grounding](docs/images/spatio_temporal.png)  
*Figure 2: Localizer improves first/last frame alignment over baseline.*

![Referred Object Captioning](docs/images/obejct_describtion.png)  
*Figure 3: ObjectCrop generates more fine-grained and accurate object descriptions.*

---

## 🛠 Installation

```bash
git clone https://gitlab.lrz.de/00000000014B9098/traffic-scene-videoqa-agent.git
cd traffic-scene-videoqa-agent
conda env create -f environment.yml
conda activate videoqa
```

---

## 📌 Usage (Only after you have downloaded the **TUMTraffic-VideoQA** dataset)

**Run inference**

```bash
python bash ./eval_2b.sh tumtraffic test
```


## 📄 License

This project is licensed under the **BSD 3-Clause License** – see the [LICENSE](LICENSE) file for details.
