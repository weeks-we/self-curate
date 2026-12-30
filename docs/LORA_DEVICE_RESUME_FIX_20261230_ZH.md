# 旧 LoRA 换卡授权与快速恢复修复

2026-12-30。用户报告旧授权哈希与round1一致，但round2为另一哈希；源码serial_config把当前物理GPU写入完整config，导致换卡误触发授权拒绝。两个哈希不同本身不能证明只有设备变化，必须由原bundle完整配置重构核验。

## 设备与研究身份分开

新增training_device_identity.py和check_training_device_resume.py。CPU预检重建bundle冻结配置的串行版本（hardware.gpu_uuids单卡、resources.gpus=1），完整哈希必须精确等于已有授权；只替换GPU UUID重算候选哈希，逐项匹配已有v1-training-request.config。任何LR、epoch、数据、模型或其他配置变化均不能通过此兼容路径。

原授权、bundle、state、各轮训练请求均不改写。显式--apply只新增training-device-bindings.json，绑定原授权文件内容与run路径、原设备和可重构的设备变体哈希。已有轮次继续使用原请求的配置哈希；新轮次使用最初授权的配置身份。实际训练设备由已有run绑定的DUAL4090_RESUME_UUID映射，manager继续管理当前卡的租约与资源检查。每次恢复都重新验证绑定，不跳过身份校验。

这修复尚未启动训练的换卡请求。若原生训练已经产生绑定旧设备的checkpoint/spec，中途换卡仍可能被原生恢复合同拒绝；本补丁不重写checkpoint或假称所有跨设备optimizer恢复已验收。历史GPU不在已验证绑定中时显式提供--historical-gpu-uuid预检，不能猜哈希。

## 按已发布消费数据恢复

用户明确要求复用已完成结果，不再每次读取全部前向中间文件。resume_gpu.sh缺省SELF_CURATE_RECOVERY_AUDIT=consumed：历史refresh仍读取校验和表并校验plan.json、result.json、records.jsonl的内容哈希，后续仍执行逐样本身份/信号/flow/Leval/最佳选集和训练消费验证；不逐个读取未消费的scoring/fwd-*归档。

这是明确缩小恢复审计范围，不声称前向归档全部未被修改。未消费归档的损坏/增删在此模式下不检查；未来消费者读取这些归档时必须按其原合同校验。运行SELF_CURATE_RECOVERY_AUDIT=full可显式恢复全文件集合与逐文件哈希审计。保留所有归档，不删除历史证据、不重新计算信号/NICE/训练。

日志[resume] refresh reuse显示verified_files与deferred_archive_files；心跳detail带当前refresh信息。尚不承诺真实站点总恢复时间，JSON记录重建和flow验证仍有成本。此修复不包括先前记录的GPU租约前移或所有I/O性能优化。

## 验证范围

runs/training-device-fix30/check.py实际执行CPU合成CLI预检与应用、trainer proxy→backend.training_spec调用，确认原请求与授权字节不变、GPU0授权/GPU6历史请求/GPU2实际执行可区分，新round3恢复原配置。拒绝LR变化、错run、篡改设备变体、已消费records损坏。refresh夹具full校验15文件，consumed只读3文件并明确延后12份归档。

未执行真实服务器/GPU/模型训练；所有实测数字为合成合同检查，不作为研究结果。相关旧17/20/67/95文件清单不覆盖本补丁；本次8文件独立清单和包在runs/training-device-fix30/。
