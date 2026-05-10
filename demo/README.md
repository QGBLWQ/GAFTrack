# GAFTrack 跟踪演示系统

基于 PyQt5 的 RGB-T 目标跟踪演示程序，支持 GAFTrack 完整模型与基线模型的实时对比。

## 架构

```
┌──────────────────┐         HTTP / SSH隧道        ┌─────────────────────┐
│   PyQt5 客户端    │ ◄──────────────────────────► │   推理服务器          │
│  (demo_app.py)   │                                │  (demo_server.py)   │
│                  │                                │                    │
│  - 视频播放       │                                │  - 模型加载          │
│  - 结果渲染       │                                │  - Session管理       │
│  - GT对比        │                                │  - 批量推理          │
│  - 时间轴回放     │                                │  - 健康检查          │
└──────────────────┘                                └─────────────────────┘
```

## 环境要求

### 服务器端（GPU机器）
- Python 3.8+
- PyTorch（与训练环境一致）
- OpenCV
- PyYAML

### 客户端（本地桌面）
- Python 3.8+
- PyQt5
- OpenCV
- NumPy
- PyYAML

## 快速开始

### 1. 启动服务器

在 GPU 服务器上：

```bash
cd /path/to/MPLT
python demo/demo_server.py --config demo/config/server.yaml
```

服务器默认监听 `0.0.0.0:8010`。

### 2. 建立 SSH 隧道

在本机（客户端机器）另开一个终端：

```bash
ssh -N -L 8010:127.0.0.1:8010 -p <服务器端口> <用户名>@<服务器地址>
```

### 3. 启动客户端

```bash
cd /path/to/MPLT
python demo/demo_app.py --config demo/config/client.yaml
```

### 4. 操作流程

1. 点击 **Connect Server** 检查服务器连接状态
2. 在序列下拉框中选择要演示的序列
3. 选择初始化模式：
   - **Dataset init.txt**：使用数据集的初始标注框，自动开启 GT 对比
   - **Manual ROI**：在第一帧手动框选目标，无 GT 对比
4. 可选勾选 **对比模式**（同时运行完整模型和基线模型）
5. 点击 **Start** 开始演示

### 界面说明

| 控件 | 功能 |
|------|------|
| 播放/暂停 | 控制播放；播放结束后变为"重置" |
| 重置 | 清空缓存，恢复初始状态 |
| 对比模式 | 左右并排显示完整 GAFM 和基线模型结果 |
| 显示门控 | 在信息面板中显示门控权重条 |
| 显示曲线 | 显示门控权重随时间变化曲线 |
| 时间轴 | 拖拽回放已缓存的帧，绿色=Full优势，红色=Baseline优势 |

### 快捷键

- **← →** 逐帧跳转时间轴（仅在时间轴有缓存范围时可用）

## 配置说明

### server.yaml

```yaml
server:
  host: "0.0.0.0"        # 监听地址
  port: 8010             # 监听端口
  project_root: "/root/autodl-tmp/mplt_baseline/MPLT"
  dataset_root: "/root/autodl-tmp/mplt/data/lasher/testingset"
  checkpoint_root: "/root/autodl-tmp/mplt_baseline/MPLT/output/checkpoints"

models:
  full_gafm:
    display_name: "Full GAFM"
    yaml_name: "ablation_1_full_gafm"
    checkpoint_path: "/path/to/GAFTrack_ep0015.pth.tar"
  baseline:
    display_name: "Baseline"
    yaml_name: "ablation_4_simple_average"
    checkpoint_path: "/path/to/GAFTrack_ep0015.pth.tar"
```

### client.yaml

```yaml
client:
  api_base_url: "http://127.0.0.1:8010"
  dataset_root: "./data/lasher/testingset"  # 仅用于客户端序列浏览
  default_sequence: "10runone"
  compare_mode: true
  display_fps: 6                # 演示播放帧率
  batch_size: 12                # 每批次请求帧数
  buffer_low_watermark: 8       # 低水位触发补充
  buffer_high_watermark: 24     # 高水位停止补充
  difference_iou_threshold: 0.2 # IoU差异阈值（时间轴标记）
  initial_buffer_seconds: 0.8   # 初始缓冲时长

  ssh_tunnel:                   # SSH隧道配置（仅在错误提示中使用）
    host: "your-server.com"
    port: 22
    user: "root"
    local_port: 8010
    remote_port: 8010
```

## 本地部署与内网穿透方案

答辩场景：宿舍主机当服务器，教室笔记本当客户端。

### 方案 A：同一局域网（推荐，最简单）

如果宿舍主机和教室笔记本连接同一个校园网且可互通：

1. 主机启动服务器：`python demo/demo_server.py`
2. 主机查看 IP：`ipconfig`（Windows）或 `ip addr`（Linux）
3. 笔记本 `client.yaml` 中将 `api_base_url` 改为 `http://<主机IP>:8010`
4. 笔记本直接启动客户端即可，无需 SSH 隧道

### 方案 B：手机热点（最稳定）

1. 主机和笔记本连接**同一个手机热点**
2. 主机启动服务器，查看热点分配的 IP（通常为 `192.168.43.x`）
3. 笔记本 `api_base_url` 设为 `http://<主机IP>:8010`
4. 直接启动客户端

**优点**：无需公网服务器，延迟最低，演示最流畅。

### 方案 C：frp 内网穿透（适用于不在同一网络的场景）

如果主机和笔记本无法在同一局域网（如主机在宿舍连校园网，笔记本在教室连另一个网络），使用 frp：

#### 前提：一台有公网 IP 的云服务器（阿里云/腾讯云轻量服务器即可）

#### 云服务器上部署 frp 服务端：

```bash
# 1. 下载 frp
wget https://github.com/fatedier/frp/releases/download/v0.61.0/frp_0.61.0_linux_amd64.tar.gz
tar -xzf frp_0.61.0_linux_amd64.tar.gz
cd frp_0.61.0_linux_amd64

# 2. 配置 frps.toml
cat > frps.toml << 'EOF'
bindPort = 7000
auth.token = "your-secure-token"
EOF

# 3. 启动服务端
./frps -c frps.toml
```

#### 宿舍主机上部署 frp 客户端：

```bash
# 1. 下载 frp（Windows 下载 frp_0.61.0_windows_amd64.zip）
# 2. 配置 frpc.toml
cat > frpc.toml << 'EOF'
serverAddr = "<云服务器公网IP>"
serverPort = 7000
auth.token = "your-secure-token"

[[proxies]]
name = "demo-server"
type = "tcp"
localIP = "127.0.0.1"
localPort = 8010
remotePort = 8010
EOF

# 3. 启动客户端
./frpc -c frpc.toml
```

#### 笔记本客户端配置：

```yaml
client:
  api_base_url: "http://<云服务器公网IP>:8010"
```

然后正常启动客户端。

**注意**：frp 方案的延迟取决于云服务器与宿舍/教室之间的网络质量。


### 方案 D：ZeroTier 虚拟局域网（免费）

适合不方便租云服务器的场景：

1. 在 [zerotier.com](https://zerotier.com) 注册并创建网络
2. 主机和笔记本都安装 ZeroTier 客户端
3. 两台机器加入同一个 Network ID
4. 在 ZeroTier 管理页面批准两台设备
5. 主机 `ipconfig` 查看 ZeroTier 分配的虚拟 IP
6. 笔记本 `api_base_url` 设为 `http://<主机ZeroTier IP>:8010`

**优点**：免费，配置简单。  
**缺点**：延迟受 ZeroTier 中转服务器影响，高峰期可能不稳定。

### 方案选择建议

| 方案 | 延迟 | 稳定性 | 成本 | 推荐场景 |
|------|------|--------|------|----------|
| A 校园网直连 | 低 | 依赖校园网 | 免费 | 同一VLAN可互通时 |
| B 手机热点 | 最低 | 最稳定 | 流量费 | **答辩首选** |
| C frp | 中 | 高 | ~50元/月 | 无法同网时 |
| D ZeroTier | 中-高 | 一般 | 免费 | 预算有限时 |

## 数据集格式

演示程序读取的数据集目录结构：

```
<dataset_root>/
├── <sequence_name>/
│   ├── visible/          # 可见光图像（RGB）
│   │   ├── 0001.jpg
│   │   ├── 0002.jpg
│   │   └── ...
│   ├── infrared/         # 红外图像（TIR）
│   │   ├── 0001.jpg
│   │   ├── 0002.jpg
│   │   └── ...
│   ├── init.txt          # 初始框（第一行用于初始化）
│   └── visible.txt       # Ground Truth（可选，用于对比）
```

支持的模态子目录别名：`visible/infrared`、`vis/inf`、`rgb/tir`、`v/i`

GT 文件优先级：`visible.txt` > `init.txt` > `infrared.txt`
