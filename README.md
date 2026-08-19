# GSoC 2026: Modernizing FFmpeg's LibTorch DNN Backend

**Student:** Raja Rathour  
**Organization:** FFmpeg  
**Mentors:** Guo Yejun, Timo Rothenpieler (Reviewers)  

## 📌 Project Overview
FFmpeg’s DNN (Deep Neural Network) module provides a unified interface to run machine learning models directly inside FFmpeg filter graphs (via `dnn_processing`, `dnn_classify`, etc.). While the TensorFlow and OpenVINO backends have seen extensive optimization, the LibTorch (PyTorch C++) backend was falling behind. 

My GSoC 2026 project aimed to modernize the LibTorch backend to make it production-ready for high-performance workloads. The project focused on three core engineering pillars:
1. **Intelligent Batching:** Grouping multiple frames into single inference requests to maximize GPU throughput.
2. **Dynamic Shapes:** Allowing the backend to gracefully handle mid-stream resolution changes.
3. **Zero-Copy GPU Tensors:** Eliminating the PCIe bottleneck by mapping hardware-decoded CUDA frames directly into LibTorch tensors in VRAM.

---

## 🚀 Key Deliverables & Contributions

### 1. High-Throughput Batch Processing (Merged)
Prior to this project, the Torch backend processed frames strictly one-by-one (`batch_size=1`). 
- **Implementation:** I implemented a frame accumulator mechanism using `torch::cat()` to pack continuous frames into a `BxCxHxW` tensor, and a distribution pipeline using `torch::split()` to assign the inference results back to their respective FFmpeg frames.
- **Edge Cases:** I also engineered proper EOS (End-Of-Stream) flushing, ensuring that partial batches are correctly processed when a video ends before filling the requested batch size.
- **Status:** ✅ Merged upstream into FFmpeg `master`.

### 2. Dynamic Shape & Parameterless Model Fixes (Merged)
- **Implementation:** Modern video streams can change resolutions dynamically. I restructured the model allocation and teardown logic to prevent race conditions during filter uninitialization and dynamic reconfiguration. Additionally, I patched a bug that prevented parameterless TorchScript models from executing.
- **Status:** ✅ Merged upstream into FFmpeg `master`.

### 3. Zero-Copy CUDA Memory Mapping (In Review)
This was the most technically complex phase of the project, completely eliminating the costly host-to-device (CPU to GPU) memory copy for inference.
- **Implementation:** I intercepted FFmpeg's `AV_PIX_FMT_CUDA` hardware frames. By utilizing `torch::from_blob` mapped with a custom memory deleter tied to FFmpeg's `AVBuffer` ref-counting system, the backend now interprets the VRAM pointer natively as a PyTorch tensor.
- **Device-to-Device Output:** The output tensor is copied directly into the downstream CUDA frame on the GPU, bypassing `sws_scale` entirely and utilizing `torch::cuda::synchronize()` to prevent asynchronous memory corruption with downstream hardware encoders (like NVENC).
- **Status:** 🟡 **PR #23848** (Review finalized, awaiting merge).

---

## 📊 Performance Benchmarks
To validate the zero-copy pipeline, I benchmarked 10 seconds of 1080p video (300 frames) using a baseline TorchScript model. 

| Pipeline Architecture | Frames | FPS | Total Processing Time |
| :--- | :--- | :--- | :--- |
| **CPU Standard Path** (RAM mapping) | 300 | 37 FPS | 8.8 seconds |
| **CUDA Zero-Copy Path** (VRAM mapping) | 300 | 50 FPS | 7.1 seconds |

*Note: Because FFmpeg currently lacks a native CUDA filter for planar-YUV to packed-RGB conversion, the zero-copy pipeline still incurs a `hwupload` penalty. Even with this bottleneck, the zero-copy mapping provides a **35% speedup**. In a true hardware-decoded (NVDEC) RGB pipeline, this FPS overhead will completely disappear, scaling throughput even higher.*

---

## 🛠️ Pull Requests & Code
- **Merged PRs:** 
  - [avfilter/dnn: add batching to LibTorch backend](https://code.ffmpeg.org/FFmpeg/FFmpeg/pulls/23693)
  - [avfilter/dnn: fix teardown race condition](https://code.ffmpeg.org/FFmpeg/FFmpeg/pulls/23891)
  - [avfilter/dnn: allow parameterless models](https://code.ffmpeg.org/FFmpeg/FFmpeg/pulls/23927)
  - [avfilter/dnn: implement zero-copy CUDA tensor mapping for Torch backend](https://code.ffmpeg.org/FFmpeg/FFmpeg/pulls/23848)

---

## 🔮 Future Work
While the LibTorch backend is now highly optimized, future GSoC contributors can expand on this foundation:
1. **ROCm / AMD GPU Support:** Extending the zero-copy mapping to natively support AMD device pointers via LibTorch's ROCm backend.
2. **Batching + Zero-Copy Integration:** Currently, zero-copy frames must be processed individually (`batch_size=1`) because `from_blob` requires contiguous memory. Future work could explore using CUDA stream concatenations or Torch `TensorList` features to batch non-contiguous hardware frames.

---

### Acknowledgements
I want to extend my deepest gratitude to Guo Yejun and Timo Rothenpieler for their rigorous code reviews, patience, and incredible technical guidance throughout the summer. Contributing to FFmpeg's core architecture has been a defining experience in my engineering career.
