# 带鸭子出去玩

## 先确认你在控制哪一组

打开比赛网内的控制台。HTTP 默认端口 8096，HTTPS 8446，Viser 8085。左上角显示「仿真」「实机观察」或「实机已解锁」。仅在隔离的可信比赛网使用，网页没有账号系统。禁止端口转发到公网。不要同时打开多个操作端。安排一人守在硬件断电开关旁。

**紧急情况点红色急停。** 说「马上急停」「停」「别动」也能触发锁定。录音到结束才识别，短词会误听，嘈杂现场不能只靠语音。按键及已识别的停词直接取消未发出的动作、音频和生成任务，向所有已解锁且连接中的机器并行发零输入和 `stop`。板上已收到的音频可能放完，断网机器无法确认收到。仿真有独立解锁按钮，实机网页不能解锁，检查净空与故障后须在本地重新启动观察程序并手动授权。

## 选模式，再选队形

- **实机 · 机载链式**支持竖列、V 字侧偏、蛇形、斜排、坐下、起立和拍翅。保持纵距，丢标停步，不能保证正横排。按钮「斜排」对应「横排」口令，方阵和围圈在链式下也只做侧偏跟随。
- **实机 · 标定顶视**用于精准并肩横排。点名、人浪、转圈必须使用标定好的顶视并校验间距。先确认标牌和场地净空。链式下这三项按钮标记「需顶视」并禁用，语音或文字请求由调度端拦截。
- **仿真**使用虚拟位姿，可以演练所有队形与表演，不连接或驱动真机。实机观察仅允许切换感知模式，运动仍需现场解锁。

## 两分钟仿真演练

1. 浏览器点「四机试听」激活音频，确认四个角色都能听到。点击 3D，橙色球是领队，按住拖动可改变视角。小地图中星号是领队。虚拟领队沿圆弧巡航，掉队时放慢，点「原地等候」或「出发」控制领队。
2. 依次点「竖列」「横排」「大雁 V 字」「方阵」「围圈」。留足变阵时间。竖列间距 0.55 m，领队与首车约 0.85 m。围圈向内面向主人。
3. 说「开始点名」，横排到位后 1 至 4 号依次喊到、拍翅、踢脚，间隔 0.38 秒。「波浪舞」按 0.45 秒依次蹲起欢呼。「蛇形游行」切回纵队并叠加正弦摆动。「转圈欢呼」同时转向并交错发声。可单独说「坐下」「起立」「请你拍翅膀」。坐下后先起立，再出发。停词在普通口令之前处理。
4. 仿真使用四个独立的 MuJoCo 动力学世界，官方 walking.onnx 和 BAM，每 20 ms 仿真时间推理一次，每次 4 个 5 ms 子步。速度反馈使用公开仿真位姿。身体间距由控制器计算，没有跨世界刚体碰撞。嘴、翅、点头、蹲起、坐姿与踢脚使用显示层动画或前向运动学，不能据此判定固件动作或力矩稳定。Viser 约每 5 个策略周期更新，实际墙钟速度取决于 CPU。

### 如何解读演练间距

101 秒演练每 5 个策略周期采样一次（10 Hz），共 1010 帧。逐帧计算四台基座中心在水平面上六对坐标的欧氏距离，取全部采样值的最小值，约 **0.396 m**（原值 0.396462 m）。该值只描述采样时刻的中心距，不代表外壳净距或连续时间最小值。四个世界不覆盖机间物理碰撞或真实光学遮挡，不能据此推断实机安全性。

## 手机与离线语音

只从操作者取得公开证书 `parade.cer`，用可信渠道核对管理员提供的 SHA-256 指纹。严禁复制服务器私钥。证书需包含目标 IP 的 SAN，手机时间应正确。

- iOS 安装描述文件后在「关于本机 → 证书信任设置」开启对该证书的完全信任。Android 在安全设置中安装 CA 证书。菜单与用户 CA 支持随系统和浏览器变化。测试完移除。不要在存在证书警告时依靠绕过警告启用收音。
- 用系统浏览器访问 `https://比赛机IP:8446/`。确认无证书告警、允许麦克风，点「开始录音」，说「排成横排」，再次点击结束，查看转写、指令和耗时。最长 6 秒。确认气泡与动作，再测试「马上急停」和锁定后「出发」被拒绝。HTTP 页面可打字或点按钮。HTTPS 返回 200 只确认网络服务。
- 中文 SenseVoice 离线识别单声道 PCM16 WAV。AISHELL-3 VITS 在 CPU 合成，四种说话人、语速及音调。默认本地规则对话，不上传录音。需要兼容聊天服务时由进程环境提供 `PARADE_LLM_BASE`（含 /v1）、`PARADE_LLM_MODEL` 和可选 `PARADE_LLM_KEY`。仅未命中口令的文本交给 Responder，返回值只用于语音，不能驱动动作。启用远端服务前确认数据许可。

## 安装和复跑

在本分支根目录工作。以下变量分别指定已有 Python 3.12 项目解释器与仓库外独立目录。已有环境应含本项目基线、ONNX Runtime、BAM、MuJoCo、Viser、NumPy、Pillow 等。不要在原环境执行 sync 或安装。系统需有 openssl 和 pdftoppm。

```bash
export P=/path/to/main/.venv/bin/python
export E="$HOME/parade-runtime"
mkdir -p "$E"/{tools,models,tls}
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 XDG_CACHE_HOME="$E/cache"
export PYTHONPATH="$PWD/src:$E/tools" PARADE_MODELS="$E/models"
export PATH="$(dirname "$P"):$E/tools/bin:$PATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv pip install --python "$P" --target "$E/tools" --no-deps --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  sherpa-onnx==2.0.4 sherpa-onnx-core==2.0.4 opencv-python-headless==5.1.0.95 \
  reportlab==5.2.0 aiohttp==3.14.5 aiohappyeyeballs aiosignal attrs frozenlist multidict yarl propcache \
  charset-normalizer idna packaging pytest pluggy pygments iniconfig ruff
```

按各自许可证从 [sherpa-onnx ASR 发布页](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) 和 [TTS 发布页](https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models) 下载下述同名 tar.bz2，校验后原样解压到 `$E/models`，不提交模型。

- `sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17`，压缩包 SHA-256 为 `7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e`。
- `vits-zh-aishell3`，压缩包 SHA-256 为 `c476bd76d7a25171014bdc1e3a38422f5af2045f43852d90dc4df67660482e20`。

设置 `LAN` 为比赛机的私网 IPv4。仅在新建目录生成证书，保留既有密钥。证书文件放在网页目录之外。

```bash
umask 077
test ! -e "$E/tls/server.key" && openssl req -x509 -newkey rsa:2048 -nodes -days 180 \
  -keyout "$E/tls/server.key" -out "$E/tls/server.pem" -subj '/CN=Dino Parade LAN' \
  -addext "subjectAltName=IP:$LAN,IP:127.0.0.1" -addext "extendedKeyUsage=serverAuth"
openssl x509 -in "$E/tls/server.pem" -outform der -out "$E/tls/parade.cer"
openssl x509 -in "$E/tls/server.pem" -noout -fingerprint -sha256
"$P" -m mjlab_microduck.rdk_dino.parade.markers "$E/markers.pdf"
"$P" -m pytest -p no:cacheprovider -sv tests/test_rdk_dino_parade.py
"$P" scripts/rdk_dino_parade_sim.py --demo "$E/replay"
"$P" scripts/rdk_dino_parade_sim.py --host "$LAN" --cert "$E/tls/server.pem" --key "$E/tls/server.key"
```

无头模式输出 `trace.jsonl` 和 `parade.png`。图中曲线是实际基座路径，圆点为末位置，星号为领队。HTTP 接口 `GET /api/state` 返回模式、机器人、气泡、事件和故障。按事件 id 请求 `GET /api/audio/{id}`。同源 POST 加 `X-Parade: 1`，`/api/command` 发 UTF-8 纯文本，`/api/voice` 发 WAV 字节，`/api/stop` 空体急停。事件缓存有界，切换口令后旧音频失效。

## 现场视觉和解锁

1. A4 原尺寸打印八页，量黑方块边长 100 mm，保留白边。字典 DICT_4X4_50。20 为主人牌，21、22、23 分别贴在 1、2、3 号背部，正面朝后且上边朝上。0 至 3 分别置于 1 至 4 号顶部，上边指向机头。主人牌用于链式时直立，顶视时水平且上边指向行进方向。相机需对焦、固定曝光和安装方向。重号、遮挡、反光、目标越界会造成观测中断。
2. 链式默认 1 号使用 `ws :8081/objects?model=yolo26n`，仅接受一个高置信度 class 0 人框并检查采集时间。板端与主机需校时。身高占比仅估算距离，先在观察模式标定。`--badge` 改用 20 号牌。后车依次通过自己的 `GET :8080/frame` 读前车背牌，约 6 Hz，初始相差 1/24 秒，503 指数退避至 2 秒。`--fx` 使用实际分辨率下标定的水平焦距像素值，同款相机需先核对内参。
3. **侧偏受视野限制。** 严格并肩时前车背牌约在侧向 90° 且近乎侧刃，前向相机无法持续观测。链式斜排等非纵队使用保留前后距离的侧偏目标，不能承诺齐平。丢标、过旧或切换感知源会清空目标并停步，重新确认后点出发。链式不执行依赖横排站定的点名、人浪或全组转圈。精确五阵型及四连招使用顶视。实机绝不使用仿真坐标补盲。
4. 顶视用 `--camera 0 --calibration "$E/corners.json"`。JSON 示例 `{"corners":[[80,40],[1200,40],[1200,680],[80,680]],"width":5.6,"height":3.2}`。按图像左上、右上、右下、左下填写实测像素和场地米数，平面坐标向右、向上为正。尽量在机顶高度标定，避免透视高度误差。所有五张牌需同帧清晰可见，先核对位置、朝向及场地余量。控制台用「机载链式」「顶视定位」切换。
5. 停掉本次仿真或另设 `--http`、`--https`，不要占用其他服务。将下列变量设为现场核实值，按 1 至 4 号排序。默认观察，未解锁不发送任何运动、动作和语音包。

```bash
"$P" scripts/rdk_dino_parade_arena.py --host "$LAN" --cert "$E/tls/server.pem" \
  --key "$E/tls/server.key" --ips "$D1" "$D2" "$D3" "$D4" --fx "$FX" \
  --camera 0 --calibration "$E/corners.json"
```

确认走路策略、固件已就绪、ToF 支持、翼板开关、电量和净空。需要运动时仅由现场操作者添加 `--unlock`，保持网页可见，在本地交互终端按提示确认。四机遥测与视觉必须新鲜。启用会设置速度上限 0.18 m/s、0.75 rad/s 和 ToF 300 mm，先用单步低速实测方向，再安排表演。无边界围栏或硬件防撞保证。

协议依据为 Hiwonder/rdk-dino_studio 的 cece72e 和 Hiwonder/rdk-dino 的 fc3af6f。控制走 `ws :8081/control`，动作和字段用 snake_case，嘴翼随 Input 保持，坐下按 sitting 状态保护 sit_toggle。WAV 原始字节发 `POST :8081/voice-message`。观察到 fallen 立即全队归零，不发起身或冲突动作，等待固件自起与稳定缓冲，8 秒未恢复单机锁定并告警，全队保守停步。网页心跳超过 1.5 秒、控制链路断开或遥测超时锁停，不自动重连解锁。现场需单独验证遮挡、转弯、避障、动作互斥、喇叭同步、急停实际制动距离及断网行为。
