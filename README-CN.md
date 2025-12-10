# 视频转场检测测试套件

本仓库包含多种开源方法，用于检测视频中的转场关键帧（镜头切换、淡入淡出、溶解等）。
目标是在集成到主 API 前进行测试和比较。

项目结构
--------
video-transitions-test/
  detectors/                     # 所有检测方法
    base.py                      # Transition 类与标签规范化
    ffmpeg_select.py             # FFmpeg select 滤镜
    ffmpeg_scdet.py              # FFmpeg scdet 滤镜
    pyscenedetect_cut_fade.py    # PySceneDetect (硬切换 + 淡入淡出)
    opencv_hist.py               # 直方图差异
    opencv_ssim.py               # SSIM 相似度
    opencv_brightness_fade.py    # 亮度斜率检测淡入淡出
    opencv_flow_motion.py        # 光流突变检测运动转场
  test_method.py                 # 运行单个方法并输出结果
  eval_transitions.py            # 与人工标注对比，输出指标

脚本说明
--------
- base.py: Transition 类和统一接口，标签规范化。
- ffmpeg_select.py: 使用 ffmpeg select 检测硬切换。
- ffmpeg_scdet.py: 使用 ffmpeg scdet 检测场景切换。
- pyscenedetect_cut_fade.py: 使用 PySceneDetect 检测硬切换和淡入淡出。
- opencv_hist.py: 直方图差异检测硬切换。
- opencv_ssim.py: SSIM 检测感知差异。
- opencv_brightness_fade.py: 亮度变化检测淡入淡出。
- opencv_flow_motion.py: 光流检测运动转场。
- test_method.py: 运行检测器，输出时间戳和结果。
- eval_transitions.py: 对比人工标注，计算精确率/召回率/F1。

使用流程
--------
1. 建立 ground_truth.txt，写入时间戳（可加标签）。
   示例:
     00:00:12.840,hard
     00:00:23.100,fade-out
     37.25,dissolve

2. 运行检测:
   python test_method.py --video input.mp4 --method ffmpeg_select --params '{"scene_thresh":0.42}' --print-stamps --dump-json out/select.json

3. 性能评估:
   python eval_transitions.py --gt ground_truth.txt --pred out/select.json --tol-sec 0.5

说明
----
- 标签集合: hard, fade-in, fade-out, fade, dissolve, motion, wipe, unknown
- 标注标签可选；若缺失，只比较时间。
- 默认容差 ±0.5 秒。
