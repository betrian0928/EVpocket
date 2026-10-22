"""Render the measured fixed-window ledger. Live evidence is kept in a separate section."""
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
path=root/'docs/experiments/assets/2026-09-07-latency-ledger-fixed.json'
data=json.loads(path.read_text(encoding='utf-8'))
group=data['groups']['profile_on']
off=data['groups']['profile_off']
pool=group['poolProfile26']['fields']
def n(x): return '未测' if x is None else f'{x:.3f}'
def stat(obj,key): return n(obj.get(key)) if obj else '未测'
out=[
'# 2026-09-07 重新核算 APP 全链路耗时',
'',
'结论：应暂停零散优化，先按实际耗时占比重新排优先级。新计时已经证明，首层池化的主要主机负担是采样点准备与检查；该路径的 JNI 输出获取/释放很小。各层、采集与显示不能一概套用这个结论。持续过热与逐窗推理是否实时必须另行判断。',
'',
'## 固定输入实验与可信范围',
'',
'输入为第二段录制 `20260907_175739`，窗口起点 91,656,000 µs，89,858 个节点。两臂均启用已验收的 direct input、native block1 bridge、epilogue128；仅切换诊断计时。8次预热、20对交替AB/BA、5对AA。诊断测试3项通过、9.934秒、零跳过。原始文件SHA256：`adddc88f5d88ad00ed882c42f12797e5f296a7a24dcfbc7ce7013394fe5219b6`。',
'',
'诊断关闭与开启的事件 wall 中位数分别为 '+stat(off['eventWallMs'],'p50')+'、'+stat(group['eventWallMs'],'p50')+' ms。开关配对差的95%区间跨零，**不能把诊断开启时更快写成提速**，也不能声称测量没有开销。后续各细分表统一使用20个诊断开启样本；不与旧测试的另一热状态拼接。',
'',
'下表使用每次样本先分解、再取均值，因此可以加总。GPU区间已从dispatch wall中扣除，嵌套image_sample子项已剔除，重复relative_coordinates先在每窗合计。P50/P90不具有可加性。',
'',
'| 事件分支的互斥区间 | 平均 ms | 占事件 wall |',
'|---|---:|---:|',
]
labels={'gpuCommandMs':'GPU命令区间（含copy/fill/barrier，不只是卷积）',
'nativePrepareMs':'Native准备（复制、校验、采样点等）',
'dispatchBeyondGpuMs':'提交/同步等dispatch剩余wall',
'nativeReadbackMs':'Native读回段（部分含finite检查）',
'nativeResidualMs':'Native内部未分项',
'phaseOutsideNativeEngineMs':'各阶段中位于engine之外的JNI/Kotlin/主机处理',
'outsideNamedPhasesMs':'具名阶段之间、入口校验等剩余wall'}
for key,value in group['meanAdditiveEventLedgerMs'].items():
    out.append(f'| {labels.get(key,key)} | {n(value)} | {100*value/group["meanEventWallMs"]:.1f}% |')
out += [f'| **事件分支总wall** | **{n(group["meanEventWallMs"])}** | **100%** |','',
'调用线程CPU平均 '+n(group['callerThreadCpuMs']['mean'])+' ms，与GPU持续时间是独立口径，不能再加到上表。Wall−CPU也不能直接等同于GPU：其中还可能包括系统调度和同步等待。这里没有统计全部系统/驱动/ORT辅助线程。','',
'## 所有事件阶段','',
'每行含该阶段主机与native调用的完整wall；GPU、CPU为其相关子区间，不作为额外时长再相加。GPU为0仅表示这个阶段无单独的native GPU计时区间（例如已合并到head_batch），不是整机GPU从未参与。','',
'| 阶段 | wall均值 ms | wall P50 | wall P90 | 线程CPU均值 | GPU区间均值 |','|---|---:|---:|---:|---:|---:|']
for s in group['stages']:
    out.append(f'| {s["stage"]} | {stat(s["wallMs"],"mean")} | {stat(s["wallMs"],"p50")} | {stat(s["wallMs"],"p90Linear")} | {stat(s.get("threadCpuMs"),"mean")} | {stat(s.get("gpuCommandMs"),"mean")} |')
out += ['', '## 首层池化的详细分解','',
'pool1 prepare平均 '+stat(pool['prepareWallMs'],'mean')+' ms，其中线程CPU '+stat(pool['prepareThreadCpuMs'],'mean')+' ms，20个CPU样本全部有效。两者接近，说明该段以实际CPU执行为主。以下子项和剩余项逐样本精确闭合。','',
'| prepare子项 | 均值 ms | P50 | P90 |','|---|---:|---:|---:|']
prepare=['eventCopyMs','featureCopyMs','positionsBatchCopyMs','externalEdgesCopyMs','eventValidationMs','featureValidationMs','positionsBatchValidationMs','externalEdgesValidationMs','tapPrepareMs','classifyArithmeticMs','flushMs','fallbackCpuSampleMs','prepareResidualMs']
for key in prepare:
    out.append(f'| {key} | {stat(pool[key],"mean")} | {stat(pool[key],"p50")} | {stat(pool[key],"p90Linear")} |')
out += ['',
'此生产resident pool1路径的JNI输出获取/实际释放合计平均 '+n(pool['jniOutputAcquireMs']['mean']+pool['jniOutputReleaseMs']['mean'])+' ms。这个测量包含实际RAII析构中的ReleaseArrayElements，不能将其解释为“所有层的JNI或所有上传都免费”。pool1 native读回平均 '+stat(pool['readbackWallMs'],'mean')+' ms；pool1阶段wall仍有Kotlin后处理等engine外成本。',
'',
'## 下一轮优化排序',
'',
'1. **首层输入准备与pool1主机循环。** 先减少同一窗口中重复扫描/临时数据准备；采样点生成与算术分类可考虑合并或几何缓存，但必须保留边界、NaN/Inf、负零、fallback及数值契约。不能为省时间删除输入验证。',
'2. **block1 GPU与layer2。** 它们占GPU主体，先加每个kernel的独立timestamp，拆开建图、卷积、残差尾及barrier，再决定线程布局或常驻GPU改造。当前只有整块GPU时间，不能凭总数认定是哪一个shader。',
'3. **其余层的主机中转。** 优先native engine外wall较大的阶段；全GPU常驻改造有潜力，但要用每条边界真实成本排序。当前所有native读回段合计仅数毫秒，不能把几十毫秒wall差全归给读回。',
'4. **检测头小段暂后置。** 部分具名小段不到0.2ms，继续逐个抠微小开销难以改变约90ms整窗。50ms目标仍需要显著减少主机工作与主要GPU阶段耗时。',
'',
'以上是依据本窗口的工程优先级，不是预计收益保证。所有候选下一轮仍需同输入交替AB/BA、AA控制、逐位或既有数值契约、完整窗口覆盖率，以及真实持续热测试。',
'',
'## 采集、窗口、显示与热状态',
'',
'完整链路包括USB拷贝→解码→同步分发→ring排队→窗口构造→RGB准备→事件分支→fusion/decode→日志尾部→结果发布→主线程轮询→显示。已新增默认关闭的USB、session、processor和native计时；固定录制实验不能填充现场链路的这些列。现场测量结果另附在本文件后部。',
'',
'仍没有独立测量的项目：USB requestWait/重挂、录制writer、RGB analyzer/YUV转换、pending与staged槽的精细等待、每个GPU shader、overlay首次onDraw和屏幕扫描完成。未测不能写0。原arrival是触发关窗批次进入session锁后、ring拷贝之前，并非曝光时间。',
'',
'主界面检测overlay现有实现每100ms轮询结果，这会增加可见结果的等待；尚未测到逐结果的实际首次绘制时刻，不能当成已测100ms延迟。RGB预览、事件预览与DAGr检测是并行支路，不可将它们的所有wall相加作为单窗总延迟。',
'',
'## 原始证据与复算',
'',
'- 固定窗口原始数据：`assets/2026-09-06-device-acceptance/210003-sept07-latency-ledger/dagr-latency-ledger.json`。',
'- 汇总：`assets/2026-09-07-latency-ledger-fixed.json`。',
'- 字段定义：`2026-09-07-pipeline-timing-field-audit.md`。',
'- 已验收优化与完整回放：`2026-09-07-roi-gpu-followup.md`。',
'- 复算：`tools/summarize_dagr_latency_ledger.py`；现场汇总：`tools/summarize_dagr_live_profile.py`。',
]
live_path=root/'docs/experiments/assets/2026-09-07-live-latency-summary.json'
if live_path.exists():
    live=json.loads(live_path.read_text(encoding='utf-8'))
    m=live['liveWindowMetricsMs']; host=live['hostInputToPublication']['metricsMs']
    out += ['', '## 十分钟真实双相机测量结果', '',
        '**持续热运行未通过。** 测试程序正常完成且没有崩溃，只代表控制流程检查通过。599.806秒观测内，热等级1/2/3分别驻留约14.18/90.15/495.47秒；第104.28秒后至结束约495.53秒没有新结果发布，也没有恢复检测。没有覆盖系统温控状态。', '',
        '**热暂停前还有一段ROI失效空档：** 第12.651秒至56.624秒之间约43.973秒没有新结果发布（窗口16,570,948→60,514,366 µs）。现场快照明确显示“未推理 · 请设置两路共同ROI”，起初系统仍为热等级1；不是热等级3暂停，也不是把零检测误当停止。该段ROI为何被清空尚缺少直接操作/来源日志，应补失效原因追踪并单独复现。', '',
        '600秒区间内341个完成的推理窗口可精确关联，旧processing的5项、processor的wall/CPU三项均逐窗零残差闭合；340个窗口实际发布，另一个结果未发布。395次RGB准备包括后来被覆盖/失效的阶段，不能与341个event调用假设一一相等。', '',
        '**有框与停止推理分开统计：** 341个推理窗口中245个有检测、96个零检测；临时测试ROI不是标定真值，这些计数不能当作mAP或准确率。暂停期间没有新推理，不计为零检测。', '',
        '| 同一341窗中的wall分项 | 均值 ms | P50 | P90 |', '|---|---:|---:|---:|']
    for key,label in [('imagePreprocessNs','RGB图像输入预处理'),('rgbTotalNs','RGB推理完整调用'),('stageGapNs','RGB完成至事件开始的组合等待'),('eventWallNs','事件分支完整调用'),('postprocessNs','融合、解码与坐标回映'),('processingNs','旧processing总时间')]:
        out.append(f'| {label} | {stat(m[key],"mean")} | {stat(m[key],"p50")} | {stat(m[key],"p90Linear")} |')
    out += ['', 'RGB完整调用内部，ORT/QNN inference均值4.525ms、输出提取/检查3.472ms；这不是独立NPU硬件时间。事件GPU区间均值31.724ms，已包含在事件wall里。真实事件窗口大小变化，因此不能将本表74.522ms和固定窗口90.979ms解释为前后提速。', '',
        '| 新增的尾部/发布口径 | 均值 ms | P50 | P90 |', '|---|---:|---:|---:|']
    for key,label in [('tailToPublishNs','旧processing截止至实际发布（340窗）'),('rgbStartToPublishNs','RGB预处理开始至发布（340窗）'),('closingBatchArrivalToPublishNs','闭窗批次session到达至发布（340窗）')]:
        out.append(f'| {label} | {stat(host[key],"mean")} | {stat(host[key],"p50")} | {stat(host[key],"p90Linear")} |')
    out += ['',
        '最后一行包含闭窗批次到达后排队、RGB、事件和结果发布，但排除更早事件、上游USB/解码与屏幕首次显示，不能称传感器到屏幕延迟。每项先按同一发布窗算，再做分布统计。', '',
        '**此前遗漏的日志尾部已量出，但不是当前主要瓶颈。** 普通324窗尾部平均0.322ms；每20窗额外诊断的17窗平均3.771ms，全部341窗平均0.493ms。发布锁平均等待0.0087ms，发布调用平均0.026ms。后续应保留这些计数，但不将删日志或改发布锁排在几十毫秒的大项前。', '',
        '### 采集与组窗：使用自己的统计分母', '',
        '| 项目 | 有效统计跨度 | 实测 |', '|---|---:|---|',
        '| ring到达至取出 | 100.505秒，136613批 | 平均1.431ms/批，包含producer拷贝 |',
        '| builder调用 | 同上 | wall平均0.158ms/批；CPU平均0.144ms/批 |',
        '| builder自身CPU（扣emit） | 同上 | 195.156ms CPU/秒 |',
        '| 全期USB预览块排队 | 596.597秒，200806块 | 平均1.035ms/块 |',
        '| 每16KiB段解码 | 同上，853316次 | wall平均0.143ms；CPU平均0.135ms |',
        '| 同步分发 | 同上，853190次 | wall平均0.025ms；CPU平均0.021ms |', '',
        'builder每秒CPU已不小，应保留在工程优先级中。其最后统计点之后约497.46秒没有input统计，不能用600秒做分母将其稀释，也不能把尾段填0。USB与builder不同线程；USB dispatch嵌含producer与renderer ingest，不能再次累加这些子项。累计日志只能给每次均值，不能伪造每批P90。', '',
        '上述100.505秒input统计差额还包括406个容量拒窗、397个窗口替换、18次按事件容量清掉排队数据（10,591,111事件）；它们必须留在覆盖率说明中。这里没有足够证据把所有缺口恢复成完整传感器窗口总数，不能宣称逐窗50ms或以已推理窗口数充当全部输入。', '',
        '### 热等级3、停止重推理之后', '',
        '只取热等级3连续观测区间内的USB首末累计快照，不跨边界插值：', '',
        '| 仍在进行的工作 | CPU消耗（ms/秒） |', '|---|---:|',
        '| 全量EVT3解码 | 154.765 |',
        '| 同步事件分发 | 25.023 |',
        '| URB到heap复制 | 4.534 |',
        '| 预览入队 | 18.498 |', '',
        'preview与reader各自有效跨度为492.515/492.464秒；解码速率约3.881百万events/秒，preview块平均排队仅0.523ms。这里只计已埋点线程区间，不是全APP功耗或全机CPU。解码后才限制预览事件率，因此将显示降到5FPS并不会让上游CPU按同比例下降。USB供电、RGB相机/ISP、显示，以及暂停时保留的QNN/Vulkan资源是否增加功耗仍需独立对照。', '',
        '热等级3的982次预览观察均使用目标5FPS；全程1189次采样均看到新的presentation时间戳和新的输入时间戳。滚动预览FPS快照中位数5.000；帧间隔约200ms。全期displayLag快照P90为20ms，只相对已解码且已接受的事件，不能消除5FPS本身的200ms刷新等待。500ms观察会重复约1秒的性能摘要，不能当成1189个独立渲染耗时样本。', '',
        'APP没有自设某个摄氏度停止阈值，依据Android reportedStatus；系统降到2或以下后才开始连续10秒恢复。此次系统持续报告3，恢复计时没有触发，不支持“10秒计时器失效”这个解释。', '',
        '### 热优化的下一轮顺序', '',
        '另有优先的可靠性检查：给共同ROI的每次设置/清空记录原因、旧新几何和generation，复现上述44秒失效区间。只有明确是几何/来源变化还是页面操作，才能决定恢复规则；不在未知原因下沿用已经不适配的旧映射。', '',
        '1. 在仅预览且所有消费者都不需要完整事件时，评估保持EVT3状态解析、减少坐标展开/写数组/分发的路径。保留完整解码作oracle，RAW记录不变；不乱丢字节块，也不把缺事件片段拼成连续50ms窗。',
        '2. 分别验证RGB低帧率实际交付、USB供电、长期暂停时释放QNN性能请求/资源的效果；不要将此前每窗power_saver失败等同于长暂停释放也无效。',
        '3. 再结合上述单窗wall排序优化block1、pool1、组窗与主要GPU块。用同输入验证和持续运行结果共同验收，不以停止出框或降低到5FPS代替解决过热。', '',
        '### 测试状态与保存', '',
        '诊断实现：392项JVM测试中391通过、1项既有忽略，零失败；发布Kotlin编译通过；3项固定输入设备检查通过。十分钟设备控制流程1项通过、607.819秒、零跳过；**热持续性与实时性未通过**。', '',
        '测试结束已恢复用户ROI，`restored-roi.xml`保存的是原手动区域；诊断偏好`restored-diagnostics.xml`为空map，默认关闭。现场测试退出DAGr测试模式。没有改写原始录制、修改温控门限或新启用其他性能候选。', '',
        '诊断APK SHA256 `14704853693586122d88303ae65373ec01a2e39b3eb21996231bf34caa76b484`；精确源码/镜像一致性、测试与安装身份见 `../design/2026-09-07/latency-profile-build.json`。此前已验收ROI/GPU优化包单独保留。', '',
        '- 完整连续日志：`assets/2026-09-07-latency-profile/210617-sept07-detailed-live/continuous-logcat.txt`。',
        '- 原始现场快照：`assets/2026-09-06-device-acceptance/210618-sept07-detailed-live/dagr-sustained.json`，SHA256 `98af04da3490880d85e769d2e3dbf00729a5fc627e15ce5a3fd768146e92153c`。',
        '- 全链路汇总：`assets/2026-09-07-live-latency-summary.json`。',
        '- 先前因系统USB未连接而未进入测量的失败尝试保存在210433目录；它不是运行中的性能失败，不混入此600秒数据。',
    ]
(root/'docs/experiments/2026-09-07-full-latency-ledger.md').write_text('\n'.join(out)+'\n',encoding='utf-8')
print('Wrote docs/experiments/2026-09-07-full-latency-ledger.md')
