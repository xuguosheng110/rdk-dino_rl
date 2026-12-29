# RDK-Dino 四机足球现场手册

当前验收覆盖同一物理场中的四机仿真、四个本地 Mock 端点、置顶图像判球和局域网服务。尚未连接真机。默认只观察，网页没有解锁入口。正式上场前须在有物理急停、有人看护的隔离场地逐台验证。网页急停依赖网络，断网时立即使用现场物理急停。

## 1　环境与版本

在仓库根目录运行下列命令。运行目录用新的可写路径，日志、模型和录像都留在仓库外。主环境遵循上游锁文件，附加包使用独立目录，避免修改 uv.lock。本次 Linux x86_64 验证使用 Python 3.12.16 和 uv 0.13.6。

```bash
export PATH="$HOME/.local/bin:$PATH"
export R="$PWD" E="$HOME/dino-match"
mkdir -p "$E"
uv sync --locked --python 3.12
uv pip install --target "$E/tools" --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  aiohttp==3.14.5 pytest==9.2.0 reportlab==5.2.0 ruff==0.17.8
uv pip install --target "$E/tools" --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  --no-deps opencv-python-headless==5.1.0.95
export PYTHONPATH="$E/tools:$R/src:$R/scripts"
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PATH="$R/.venv/bin:$E/tools/bin:$PATH"
scripts/check_gpu_health.sh
python -m pytest -sv tests/test_rdk_dino_soccer.py
python -m pytest -q -rs --tb=short
```

替换主项目默认索引会令锁文件检查失败。保留原索引和锁文件，附加 OpenCV 复用项目已锁定的 NumPy。上游坐标和协议以下列版本为准。

- [RL 基线 50cb10e](https://github.com/Hiwonder/rdk-dino_rl/tree/50cb10e23140100355908f096b96c9d4a515b14a)。复用 scripts/infer_policy.py 的 load_velocity_replay、VelocityReplayPolicy、BAM 转换和延迟队列。行走文件 src/mjlab_microduck/rdk_dino/teachers/walking.onnx 的 SHA256 为 `017254d6933cce73ca363b6e01cae3775e011f81fe5fed288b1314559f2cf43c`，输入 61、输出 14。BAM 提交为 `62bd8ce12154340be97e06f7f41a0ca8f116d967`。
- [Studio cece72e](https://github.com/Hiwonder/rdk-dino_studio/tree/cece72e8a44f9680df0daab30edffbd322f1d5e8/webpadd)。查 src/control.rs、browser_session.rs、commands.rs、telemetry.rs、object_detection.rs 和 worker/color_detection.py。WebSocket 消息用 snake_case，控制端先发中立 input，再发 set_speed，读取 controls 的速度和 drive 模式以及 status。10 Hz 遥测、20 Hz 输入，线速度上限 0.16 m/s，转向上限 0.7 rad/s。action 使用 stop、kick_left 或 kick_right。
- [mediad fc3af6f](https://github.com/Hiwonder/rdk-dino/blob/fc3af6ff14c79570780b039b23ae862e278299bf/mediad/src/web.rs) 的 /frame 返回已转正 PNG，快照信号量容量为 4。每机默认 6 Hz，四机错峰、共用两个请求名额。503 或失败后约 0.4 秒起指数退避，最多 2 秒。机载图像超过 0.55 秒或遥测超过 0.45 秒即锁停该机。

## 2　先跑仿真与裁判台

在各终端设置上述环境，HOST 设为比赛网卡地址。仅在可信的隔离局域网开放端口，服务未提供公网认证。第一次编译场景和加载网格需要时间。

```bash
export HOST=127.0.0.1
python scripts/rdk_dino_soccer_sim.py --headless --seconds 12 --out "$E/run-$(date +%s)"
python scripts/rdk_dino_soccer_sim.py --host "$HOST" --out "$E/live" --port 8084
# 另一终端
python scripts/rdk_dino_soccer_arena.py --host "$HOST" --out "$E/console" --sim "$E/live" --port 8095
```

浏览器打开 HOST 的 8084 端口看 Viser，8095 端口看置顶视频和裁判事件。首轮自动开始，结束后 3D 保留终局，点 Replay 重开物理仿真。裁判台直播当前轮，结束后循环播放原 MP4，并按日志同步展示比分。回放中的候场换队不改变已录比赛。前台运行用 Ctrl+C 分别退出。每次新开一轮都使用新目录。录像保存在 referee.mp4，轨迹、行为、报警与判罚保存在 events.jsonl，结束封装后再下载视频。

场地 2.20 × 1.44 m，球门净宽按 0.90 m 标定，球直径 92 mm。固定进攻重开场景中，0、1 为红队，2、3 为蓝队。四台独立策略每 20 ms 推理一次，每次推进四个 5 ms 物理步。机载感知采用机体朝向的理想视锥投影，忽略真实遮挡、镜头误差及检测漏报。策略只接收可见目标的相对角度、距离和自身保护状态，队内用球距与 12 cm 滞回切换主攻。近球时若看不到对方球笼、朝向本方球门或未对齐，先侧绕。协防留出近球空间，近邻触发避让，观测长时间不变会尝试退转。仿真使用步态推球，未实现倒地后重新摆正模型。

置顶独立渲染 800 × 520、10 fps。按四角投影，以球心越过门线一个半径、交点距两门柱至少一个半径作为得分条件，球回到场内再解锁计数。遮挡或漏检时需裁判复核。实测开球后 3.01 秒 0 号右脚接触，6.62 秒红队进蓝门，最终 1 比 0。JSONL 的 contact.physics_time 是物理时钟，t 是最近一次取帧时钟。6.12 秒还出现 3 号位置变化过小告警，原地转向可能触发此提示。该案例不能说明任意站位的胜率或真机精度。

## 3　现场接线、贴纸与标定

1. 四机与裁判电脑连接 rdk5.8，检查处于 192.168.10.0/24，关闭该比赛网络的客户端隔离或请网络管理员放通同网段互访。双网卡时用 ip route get 核对选路。只扫描指定网段，最多并发 4 个地址，只访问 8081/health 和 8090/api/info，不保存原始响应。健康 ready、Studio、非 demo 均应满足，按贴纸 0、1、2、3 记录实际 IP。发现为空不能证明机器人故障。
2. 以实际大小打印三页 A4，关闭适应纸张，尺量校验线 100 mm。ID 10 红门、11 蓝门，黑方块边长 160 mm，贴在球笼后方朝向场内，避开门线。0–3 号机顶贴纸边长 55 mm，留 8 mm 白边，不遮镜头或关节。固定顶视相机，红门在画面左侧。使用亮绿色球和无相近颜色的哑光地垫。
3. 可先单独运行裁判台观察相机。USB 输入用设备序号，RTSP/MJPEG 用可被 OpenCV 打开的流地址。不要在命令、脚本或日志放摄像头凭据。画面稳定后点“四角标定”，按左上、右上、右下、左下顺序点击比赛场地四角，排除球笼纵深。相机移动后重新标定。用实物慢推球验证两门、门柱外、停留与回场去重。
4. 确认四个机顶标识可见，按半场分组要求左侧两台为红、右侧两台为蓝。也可随机均分，或勾选两个红队编号后应用换队。每次新建裁判进程都须重新标定和分组。

```bash
python scripts/rdk_dino_discover.py
python -m mjlab_microduck.rdk_dino.soccer.markers "$E/markers"
python scripts/rdk_dino_soccer_arena.py --camera 0 --out "$E/observe" --host "$HOST"
```

## 4　到货后的联调与开赛

先在原厂控制台验证电量、温度、固件版本、回零、站稳、行走策略、相机方向、ToF 与物理急停。逐台架空检查输入方向、限速和断连。确认原厂遥控已释放控制权。仅在四机与场地安全条件具备后使用以下显式联调入口，先退出占用同一端口的观察进程。IP0 至 IP3 须按贴纸顺序给出，启动阶段会设置共享限速并持续发送中立心跳，尚未开始运动。

```bash
python scripts/rdk_dino_soccer_arena.py --camera 0 --host "$HOST" --out "$E/competition" \
  --robots "$IP0" "$IP1" "$IP2" "$IP3" --hz 6 --timeout 14 &
arena_pid=$!
# 须先完成上述标定、队伍及安全检查。只有现场操作者明确开赛时才单独执行下一行。
kill -USR1 "$arena_pid"
# 比赛结束先在网页全员急停，确认实机停止，再退出本进程
kill -TERM "$arena_pid"
```

- 本地 SIGUSR1 才能开赛。红队一次、蓝队两次嘴部触发提示，实际声音取决于板端音效设置。默认关闭临门踢球，确认固件动作、安全距离和支撑脚后可另加 --kick。必须现场校验左右脚、出脚间隔与动作回执。
- 每台仅使用本机 8081/objects 的 yolo26n 类 32，像素框为左上、右下端点 x1,y1,x2,y2。8081/colors 为单参考色 Lab，框为 x,y,w,h，原始图像旋转由 --rotation 校正。8080/frame 独立做 HSV 球和红蓝门色标、ArUco 识别。优先用门标，距离估计基于 90° 水平视场和标称尺寸。须现场核验 BPU 模型是否安装、类别映射、曝光、阈值、视角和带宽。顶视轨迹不进入运动规划，顶视失联会安全停赛。
- fallen 到达立即归零并禁止冲突动作，由固件负责自起。持续站稳 0.8 秒且没有其他锁才可继续，倒地默认超时 14 秒，仅锁停该机并记录 fall_timeout。实机自起能力、触发时序和恢复姿态待测。持续锁停时保留现场，人工处理后结束本轮再开。顶视另有位置停滞、越界和标记倾斜告警，标记遮挡时以人工判断为准。
- 断线后对应机器人保持锁停，重新连接不会自动恢复。全员急停发送中立输入及 stop，并锁存、结束本轮录像。必须逐台现场确认，发现无响应立即物理停机。断连、消息拒绝、急停失败或画面卡顿不得直接续赛。退出后检查共享限速是否需在原厂控制台恢复。再次开赛应新建进程并重新确认现场。
- 裁判台无画面时检查采集源、权限、流编码和是否被其他程序占用。误判时检查绿球、反光、标记尺度与透视方向。看到 503 先降低 --hz，检查网络及板端媒体负载。记录是固定帧率，实际时间以 JSONL 和计时器为准。

## 5　GPU 维护

历史排障由维护方记录。连续运行 82 天后，7.0.0-38-generic 的桌面仍占用 595.91.07 内核模块，自动更新将用户态切到 595.99.02，造成 NVML 不匹配。7.0.0-48-generic 也缺配套模块。修复后本次核验为 7.0.0-56-generic、RTX 3070、595.112.07、无待重启标记。脚本只读检查模块、NVML、重启标记和 apt 生效规则。

```bash
scripts/check_gpu_health.sh
(cd "$E" && uv run --project "$R" --no-sync train Mjlab-Velocity-Flat-RDK_Dino --env.scene.num-envs 64 --agent.max-iterations 5)
(cd "$E" && uv run --project "$R" --no-sync train Mjlab-Velocity-Flat-RDK_Dino --env.scene.num-envs 64 --agent.max-iterations 5 --env.sim.nconmax 128)
```

两次均在 CUDA 上完成 5 轮、7680 步。原始运行有 24 条接触缓冲区溢出警告，单次命令增大 nconmax 至 128 后为 0。未修改上游默认值。该测试验证 Warp 训练环境，比赛仿真走 CPU MuJoCo、ONNX Runtime 和 BAM。自动更新黑名单会延后安全修复，应安排专门维护窗口，成套更新内核、头文件、对应 NVIDIA 模块、驱动和用户态库，核对目标内核模块、留好回退内核，获批重启后复查版本、桌面、NVML、黑名单与 Warp。

## 6　同环境回归结果

在上述基线与功能分支分别运行完整 pytest。基线 318 通过、10 失败、1 跳过，功能分支 327 通过、10 失败、1 跳过。新增足球 9 项全过。两边都因 x86_64 跳过 test_aarch64_cuda_torch.py 的 test_installed_torch_actually_sees_the_gpu。以下 10 项两边的失败 ID 和首个缺失文件一致，文件相对 training/rdk_dino，测试模块省略 test_rdk_dino_ 前缀和 .py。

| 模块 | 测试 | 缺失资产 |
|---|---|---|
| ball_kick_continuation | test_kick_only_ppo_strictly_resumes_existing_checkpoint_with_bounded_std[left] | checkpoints/ball_kick_left/model_28258.pt |
| ball_kick_continuation | test_kick_only_ppo_strictly_resumes_existing_checkpoint_with_bounded_std[right] | checkpoints/ball_kick_right/model_24749.pt |
| ball_kick_continuation | test_mirror_kick_checkpoint_strict_load_and_symmetry | checkpoints/ball_kick_right/model_24749.pt |
| ball_kick_continuation | test_optional_board_limit_clip_and_train_script_build | checkpoints/ball_kick_left/model_28258.pt |
| ground_pick_continuation | test_agent_continuation_bounds_exploration_and_loads_base_checkpoint | checkpoints/ground_pick/pick_13750.pt |
| ground_pick_continuation | test_ground_pick_train_script_builds_configs_without_gpu | checkpoints/ground_pick/pick_13750.pt |
| kick_mirror | test_mirror_kick_onnx_right_to_left_and_roundtrip | policies/ball_kick_right.onnx |
| sitstand_continuation | test_promoted_rdk_dino_sitstand_policy_and_provenance | provenance.json |
| standup_supine | test_eval_script_resets_slew_servo_state_between_cases | policies/stand.onnx |
| velocity_continuation | test_promoted_rdk_dino_velocity_policy_and_provenance | provenance.json |

基线没有提交 training/rdk_dino 目录。未改原测试或补造文件。无头仿真和四机 Mock 的文件访问跟踪均未访问该目录。真机适配器通过网络读板端检测和遥测，踢球调用固件动作，不加载本地训练检查点。板端能力仍需逐台确认。
