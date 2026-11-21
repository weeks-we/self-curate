# EXP001资产与镜像准备清单

本表从当前sources.json／environment-lock.json生成，只确认配置及固定引用；不声称本机已经下载权重或构建CUDA镜像。所有真实下载／构建在工作站完成。

| Key | HF／官方地址 | 固定revision | 用途 |
|---|---|---|---|
| qwen9b | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | c202236235762e1c871ad0ccb60c8ee5ba337b9a | model |
| qwen4b | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a | model |
| llama8b | [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | 0e9e39f249a16976918f6564b8830bc894c89659 | model |
| taco_train | [BAAI/TACO](https://huggingface.co/datasets/BAAI/TACO) | d593ed0a2becbbc952230bb89be09189bf1056dc | dataset |
| numina | [project-numina/NuminaMath-1.5](https://huggingface.co/datasets/project-numina/NuminaMath-1.5) | 1b05109f9e5c1ad06c0663519502416c30b300f8 | dataset |
| personas_if | [allenai/tulu-3-sft-personas-instruction-following](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following) | fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e | dataset |
| livecodebench | [livecodebench/code_generation_lite](https://huggingface.co/datasets/livecodebench/code_generation_lite) | 0fe84c3912ea0c4d4a78037083943e8f0c4dd505 | final_test |
| humaneval_plus | [evalplus/humanevalplus](https://huggingface.co/datasets/evalplus/humanevalplus) | d32357cf319e50e9c8d8dab5ea876c72b0fd321b | final_test |
| mbpp_plus | [evalplus/mbppplus](https://huggingface.co/datasets/evalplus/mbppplus) | b2d74c91837c3f2a20c1299ae98133cbe7cfa077 | final_test |
| bigcodebench | [bigcode/bigcodebench](https://huggingface.co/datasets/bigcode/bigcodebench) | b74c0d0bf70d2c0bc459be537895cca163007f1a | final_test |
| math500 | [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be | final_test |
| aime25 | [math-ai/aime25](https://huggingface.co/datasets/math-ai/aime25) | 563bb8404243c5f09de6ec262f2db674fe5bce9b | final_test |
| aime26 | [math-ai/aime26](https://huggingface.co/datasets/math-ai/aime26) | 79037aebdb6580008fb960d17cb21fd3099083e3 | final_test |
| olympiad | [Hothan/OlympiadBench](https://huggingface.co/datasets/Hothan/OlympiadBench) | 91184b52131e7fc9455fef848035173aea8cc01a | final_test |
| gsm_plus | [qintongli/GSM-Plus](https://huggingface.co/datasets/qintongli/GSM-Plus) | 3b708db57b96a16e8e3368ed2956990c0809440e | final_test |
| ifeval | [google/IFEval](https://huggingface.co/datasets/google/IFEval) | 966cd89545d6b6acfd7638bc708b98261ca58e84 | final_test |
| ifbench | [allenai/IFBench_test](https://huggingface.co/datasets/allenai/IFBench_test) | ed7c12452594b7028b15807b86d3938150b663ae | final_test |
| multi_if | [facebook/Multi-IF](https://huggingface.co/datasets/facebook/Multi-IF) | 0ab97ce0b45c7f57772e8ba2ac1616f4b00bd3aa | final_test |
| evalplus_grader | [evalplus_grader](https://github.com/evalplus/evalplus.git) | 26d6d00bb1fd0fa37f39c99d5290da67891d1c5e | git |
| lcb_grader | [lcb_grader](https://github.com/LiveCodeBench/LiveCodeBench.git) | 28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24 | git |
| bcb_grader | [bcb_grader](https://github.com/bigcode-project/bigcodebench.git) | 09dd993f46c3fbf3a799465bb96d524edcb0b199 | git |
| taco_grader | [taco_grader](https://github.com/FlagOpen/TACO.git) | 245eba3beb2d23a07082307de303de2589e4321a | git |
| ifeval_grader | [ifeval_grader](https://github.com/google-research/google-research.git) | c878a53ec1764bcb91a6178dc5c315202a3b5fa2 | git |
| ifbench_grader | [ifbench_grader](https://github.com/allenai/IFBench.git) | 488918665d53f867fa908a293769ec6e71e74aec | git |
| multi_if_grader | [multi_if_grader](https://github.com/facebookresearch/Multi-IF.git) | 1cdb53ed18499ad729e0766e5d3099dd5344406f | git |
| olympiad_grader | [olympiad_grader](https://github.com/OpenBMB/OlympiadBench.git) | ba5b26a7e2849940b598a9159c1190daa2b9175f | git |
| taco_test | [BAAI/TACO](https://huggingface.co/datasets/BAAI/TACO) | d593ed0a2becbbc952230bb89be09189bf1056dc | final_test_reserved |

| 镜像用途 | 已锁定基础镜像 |
|---|---|
| gpu | `vllm/vllm-openai@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484` |
| prepare_grader | `python@sha256:05a994d2344eb364cc186910f4fc8786a38215f39f00d0acc25bff33a08f4177` |
| bigcodebench | `bigcodebench/bigcodebench-evaluate@sha256:1327bddf60be9bc241648c59e6060cac4ca50248a0588ab735cd0200b17cc8c2` |

最终项目镜像digest与pip freeze由本站构建产生；GPU UUID、挂载、容器平台能力和GPU容量由本站预检填入。静态链接／digest一致不等于模型分片完整或容器可运行。
日志／结果时间-ID、Initial硬门、GPU生成与CPU判分、断点恢复及自动标签发布以HANDOFF_EXP001_ZH.md为准。
