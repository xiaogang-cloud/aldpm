"""节点管理：状态获取、模型部署、推理执行"""
import json
import os
import time
from dataclasses import dataclass
from typing import Dict

import numpy as np

from deploy.ssh_client import SSHConnectionPool
from utils.system_metrics import parse_tegrastats_power_mw


@dataclass
class RealNodeState:
    gpu_usage: float       # [0, 1]
    memory_usage: float     # [0, 1]
    bandwidth: float        # [0, 1] 网络可用性
    queue_length: float     # [0, 1] 待处理任务比例
    load_history: float     # 近期平均负载


class NodeStateFetcher:
    """从 Jetson 板子获取实时状态"""

    @staticmethod
    def _safe_float(val: str, default: float = 0.0) -> float:
        try:
            return float(val.strip())
        except (ValueError, AttributeError):
            return default

    @staticmethod
    def _safe_int(val: str, default: int = 0) -> int:
        try:
            return int(val.strip())
        except (ValueError, AttributeError):
            return default

    @staticmethod
    def fetch(pool: SSHConnectionPool, node_id: int, model_count: int = 1) -> RealNodeState:
        nc = pool.get(node_id)
        if nc is None or not nc.connected:
            return RealNodeState(gpu_usage=0.0, memory_usage=0.0, bandwidth=0.0, queue_length=0.0, load_history=0.0)

        # 一条命令取所有指标，避免多次 SSH 往返
        cmd = (
            "gpu=$(cat /sys/devices/gpu.0/load 2>/dev/null || echo 0); "
            "mem=$(free 2>/dev/null | awk '/^Mem:/{printf \"%.4f\", $3/$2}' || echo 0); "
            "bw=$(ping -c 1 -W 1 192.168.3.1 2>/dev/null | awk -F'/' 'END{print $5}' || echo 999); "
            "queue=$(ls /tmp/aldpm_running_*.lock 2>/dev/null | wc -l || echo 0); "
            "load1=$(cat /proc/loadavg 2>/dev/null | awk '{print $1}' || echo 0); "
            "echo \"GPU=$gpu|MEM=$mem|BW=$bw|Q=$queue|LOAD=$load1\""
        )
        try:
            code, out, _ = nc.run(cmd, timeout=5.0)
            data = {}
            for part in out.split("|"):
                if "=" in part:
                    k, v = part.split("=", 1)
                    data[k] = v.strip()
            gpu = min(1.0, max(0.0, NodeStateFetcher._safe_float(data.get("GPU", "0")) / 1000.0))
            mem = min(1.0, max(0.0, NodeStateFetcher._safe_float(data.get("MEM", "0"))))
            rtt = NodeStateFetcher._safe_float(data.get("BW", "999"), 999.0)
            bw = max(0.0, min(1.0, 1.0 - (rtt - 0.5) / 50.0))
            running = NodeStateFetcher._safe_int(data.get("Q", "0"))
            queue = min(1.0, running / max(1, model_count))
            la = NodeStateFetcher._safe_float(data.get("LOAD", "0"))
            load_hist = min(1.0, la / 8.0)
        except Exception:
            gpu = mem = bw = queue = load_hist = 0.0

        return RealNodeState(
            gpu_usage=gpu,
            memory_usage=mem,
            bandwidth=bw,
            queue_length=queue,
            load_history=load_hist,
        )


class EnvChecker:
    """预检远程节点的 conda torch241 环境和依赖包"""

    # (pip 包名, import 名)
    REQUIRED_PACKAGES = [("torch", "torch"), ("torchvision", "torchvision"),
                         ("numpy", "numpy"), ("opencv-python", "cv2"), ("Pillow", "PIL")]

    @staticmethod
    def _detect_static(nc, env_name: str = ""):
        # 先探测 HOME，再构造绝对路径（$HOME 在非交互 SSH shell 中可能不展开）
        code, out, _ = nc.run("echo $HOME")
        home = out.strip()
        conda_paths = [f"{home}/miniforge3", f"{home}/miniconda3", "/usr/local/miniforge3", f"{home}/anaconda3"]
        for base in conda_paths:
            code, out, _ = nc.run(f"test -f {base}/etc/profile.d/conda.sh && echo FOUND || echo NO")
            if "FOUND" in out:
                src = f"source {base}/etc/profile.d/conda.sh"
                python_cmd = f"conda run -n {env_name} python" if env_name else "python"
                return src, f"{src} && {python_cmd}"
        return None, None

    def __init__(self, pool: SSHConnectionPool, env_name: str = "torch241"):
        self.pool = pool
        self.env_name = env_name

    def _detect(self, nc):
        src, rc = self._detect_static(nc)
        if src is None:
            return None, None
        return src, f"{src} && conda run -n {self.env_name} python"

    def check(self, node_id: int) -> dict:
        nc = self.pool.get(node_id)
        if nc is None or not nc.connected:
            return {"connected": False}

        result = {"connected": True, "env_ok": False, "packages_ok": False, "errors": []}
        src, rc = self._detect(nc)
        if src is None:
            result["errors"].append(f"conda 未找到 (已尝试 ~/miniconda3, /usr/local/miniforge3, ~/anaconda3)")
            return result

        # 1. 检查 torch241 环境是否存在
        code, out, err = nc.run(f"{rc} -c \"print('FOUND')\"")
        if "FOUND" not in out:
            print(f"    {self.env_name} 不存在或 conda 不可用")
            print(f"    stdout: {out.strip()[-200:]}")
            print(f"    stderr: {err.strip()[-300:]}")
            result["errors"].append(f"{self.env_name} 环境未就绪: {err.strip()[-300:]}")
            return result
        result["env_ok"] = True

        # 2. 检查依赖包 — 一条命令测所有 import，避免多次 conda run 启动开销
        imports = "; ".join(f"import {import_name}" for _, import_name in self.REQUIRED_PACKAGES)
        code, out, err = nc.run(f"{rc} -c \"{imports}; print('ALL_OK')\"", timeout=30)
        if "ALL_OK" in out:
            result["packages_ok"] = True
            return result

        # 逐个排查缺了哪个
        missing_pip = []
        for pip_name, import_name in self.REQUIRED_PACKAGES:
            code, out2, _ = nc.run(f"{rc} -c \"import {import_name}; print('OK')\"")
            if "OK" not in out2:
                missing_pip.append(pip_name)
                print(f"    缺 {pip_name}")
        if missing_pip:
            print(f"    安装 {missing_pip}...")
            code, out, err = nc.run(f"{src} && conda run -n {self.env_name} pip install {' '.join(missing_pip)}", timeout=300)
            print(f"    {out.strip()[-300:]}")
            if err.strip():
                print(f"    err: {err.strip()[-300:]}")
            for pip_name, import_name in self.REQUIRED_PACKAGES:
                if pip_name in missing_pip:
                    code, out2, err2 = nc.run(f"{rc} -c \"import {import_name}; print('OK')\"")
                    if "OK" not in out2:
                        result["errors"].append(f"安装 {pip_name} 失败: {err2.strip()[-200:]}")
                        return result
        result["packages_ok"] = True
        return result


class ModelDeployer:
    """管理远程节点上的模型文件和推理脚本"""

    def __init__(self, pool: SSHConnectionPool, remote_workspace: str = "", workspace_subdir: str = "vgg-19"):
        self.pool = pool
        self.remote_ws = remote_workspace or self._detect_workspace()
        self.workspace_subdir = workspace_subdir  # "vgg-19" or "Resnet-50"

    def _detect_workspace(self) -> str:
        for nc in self.pool.nodes.values():
            if nc.connected:
                code, out, _ = nc.run("echo $HOME")
                home = out.strip()
                if home:
                    return home
        return "/home/wxg"

    @property
    def _ws_sub(self) -> str:
        return f"{self.remote_ws}/{self.workspace_subdir}"

    def check_readiness(self, node_id: int, model_files: Dict[int, str]) -> Dict[str, bool]:
        """
        检查远程节点是否就绪：
          - 推理脚本 infer.py 存在
          - 所有模型 .pt 文件存在
        """
        nc = self.pool.get(node_id)
        if nc is None or not nc.connected:
            return {"connected": False}

        results = {"connected": True}
        sub = self._ws_sub

        # 检查推理脚本
        results["infer_script"] = nc.file_exists(f"{sub}/infer.py")

        # 检查所有模型文件 (在 {sub}/checkpoints/ 下)
        for model_id, fname in model_files.items():
            results[f"model_{model_id}"] = nc.file_exists(f"{sub}/checkpoints/{fname}")

        # 检查 conda 环境中的 torch cuda
        src, rc = EnvChecker._detect_static(nc, env_name="torch241")
        if rc:
            _, out, _ = nc.run(f"{rc} -c 'import torch; print(torch.cuda.is_available())' 2>/dev/null")
            results["torch_cuda"] = "True" in out
        else:
            results["torch_cuda"] = False

        return results

    def deploy_script(self, node_id: int, local_script: str):
        """将推理脚本传输到远程节点"""
        nc = self.pool.get(node_id)
        if nc is None:
            return False
        try:
            sftp = nc.client.open_sftp()
            nc.run(f"mkdir -p {self._ws_sub}")
            sftp.put(local_script, f"{self._ws_sub}/infer.py")
            sftp.close()
            nc.run(f"chmod +x {self._ws_sub}/infer.py")
            return True
        except Exception as e:
            print(f"  脚本部署失败: {e}")
            return False

    def deploy_model(self, node_id: int, local_model: str, remote_name: str):
        """将单个模型文件传输到远程节点的 checkpoints/"""
        nc = self.pool.get(node_id)
        if nc is None:
            return False
        try:
            sftp = nc.client.open_sftp()
            nc.run(f"mkdir -p {self._ws_sub}/checkpoints")
            sftp.put(local_model, f"{self._ws_sub}/checkpoints/{remote_name}")
            sftp.close()
            return True
        except Exception as e:
            print(f"  模型部署失败: {e}")
            return False


class InferenceRunner:
    """在远程节点上执行推理"""

    def __init__(self, pool: SSHConnectionPool, remote_workspace: str = "", workspace_subdir: str = "vgg-19"):
        self.pool = pool
        self.remote_ws = remote_workspace or self._detect_workspace()
        self.workspace_subdir = workspace_subdir  # "vgg-19" or "Resnet-50"
        self._power_sessions: dict[tuple[int, str], float] = {}

    def _detect_workspace(self) -> str:
        for nc in self.pool.nodes.values():
            if nc.connected:
                code, out, _ = nc.run("echo $HOME")
                home = out.strip()
                if home:
                    return home
        return "/home/wxg"

    @property
    def _ws_sub(self) -> str:
        return f"{self.remote_ws}/{self.workspace_subdir}"

    def _build_src(self, nc) -> str:
        src_conda, _ = EnvChecker._detect_static(nc)
        return src_conda or "source ~/miniconda3/etc/profile.d/conda.sh"

    def start_power_sampling(self, node_id: int, token: str, interval_ms: int = 100) -> bool:
        """Start board-input power sampling before queueing/warmup for one request."""
        if not token.replace("_", "").isalnum():
            raise ValueError("power sampling token must be alphanumeric")
        nc = self.pool.get(node_id)
        if nc is None or not nc.connected:
            return False
        log_path = f"/tmp/aldpm_power_{token}.log"
        pid_path = f"/tmp/aldpm_power_{token}.pid"
        command = (
            "if command -v tegrastats >/dev/null 2>&1; then "
            f"rm -f {log_path} {pid_path}; "
            f"nohup tegrastats --interval {int(interval_ms)} --logfile {log_path} "
            f">/dev/null 2>&1 & echo $! > {pid_path}; echo STARTED; "
            "else echo UNAVAILABLE; fi"
        )
        _, output, _ = nc.run(command, timeout=5.0)
        if "STARTED" in output:
            self._power_sessions[(node_id, token)] = time.monotonic()
            return True
        return False

    def stop_power_sampling(self, node_id: int, token: str, idle_power_mw: float = 0.0) -> dict:
        """Stop tegrastats and approximate incremental request energy in mJ."""
        nc = self.pool.get(node_id)
        started = self._power_sessions.pop((node_id, token), None)
        if nc is None or not nc.connected or started is None:
            return {"available": False, "energy_mj": None, "samples": 0}
        log_path = f"/tmp/aldpm_power_{token}.log"
        pid_path = f"/tmp/aldpm_power_{token}.pid"
        command = (
            f"if test -f {pid_path}; then kill $(cat {pid_path}) >/dev/null 2>&1 || true; fi; "
            "sleep 0.2; "
            f"cat {log_path} 2>/dev/null || true; "
            f"rm -f {log_path} {pid_path}"
        )
        _, output, _ = nc.run(command, timeout=5.0)
        powers = [value for line in output.splitlines()
                  if (value := parse_tegrastats_power_mw(line)) is not None]
        elapsed_seconds = max(0.0, time.monotonic() - started)
        if not powers:
            return {"available": False, "energy_mj": None, "samples": 0,
                    "duration_ms": elapsed_seconds * 1000.0}
        average_power_mw = float(np.mean(powers))
        energy_mj = max(0.0, average_power_mw - idle_power_mw) * elapsed_seconds
        return {
            "available": True,
            "energy_mj": energy_mj,
            "samples": len(powers),
            "average_power_mw": average_power_mw,
            "idle_power_mw": idle_power_mw,
            "duration_ms": elapsed_seconds * 1000.0,
        }

    def warmup_async(self, node_id: int, model_name: str) -> "threading.Thread | None":
        """异步预热节点 GPU — 加载模型 + 3 次 dummy forward，在 tick_delay 期间完成"""
        import threading
        nc = self.pool.get(node_id)
        if nc is None or not nc.connected:
            return None

        sub = self._ws_sub
        src = self._build_src(nc)
        warmup_cmd = (
            f"{src} && "
            f"cd {sub} && "
            f"conda run -n torch241 python -c \""
            f"import torch; "
            f"m=torch.load('checkpoints/{model_name}',map_location='cuda',weights_only=False).eval(); "
            f"d=torch.randn(1,3,416,416,device='cuda'); "
            f"fp16=next(m.parameters()).dtype==torch.float16; "
            f"[m(d.half() if fp16 else d) for _ in range(3)]; "
            f"torch.cuda.synchronize(); "
            f"print('WARM_OK')\""
        )

        def _run():
            try:
                nc.run(warmup_cmd, timeout=60)
            except Exception as e:
                print(f"  WARN node{node_id} 预热异常: {e}")

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        return t

    def run(self, node_id: int, model_id: int, model_name: str,
            frame_start: int, frame_end: int, video_path: str = "archive/DETRAC-Images/DETRAC-Images/MVI_40902",
            timeout: float = 300.0) -> Dict:
        """在指定节点上用指定模型推理指定帧范围，返回 mAP 和延迟"""
        nc = self.pool.get(node_id)
        if nc is None or not nc.connected:
            return {"success": False, "error": "节点未连接", "mAP": 0.0}

        lock_file = f"/tmp/aldpm_running_{node_id}.lock"
        output_name = f"results_n{node_id}_f{frame_start}_{frame_end}"
        sub = self._ws_sub

        src = self._build_src(nc)
        cmd = (
            f"{src} && "
            f"touch {lock_file} && "
            f"cd {sub} && "
            f"conda run -n torch241 python infer.py "
            f"--model checkpoints/{model_name} "
            f"--input {video_path} "
            f"--frame-start {frame_start} "
            f"--frame-end {frame_end} "
            f"--output {output_name}.mp4 "
            f"--conf-threshold 0.15 "
            f"2>&1; "
            f"cat {sub}/{output_name}_result.json 2>/dev/null || echo '{{\"mAP\":0,\"total_time_s\":0}}'; "
            f"rm -f {lock_file}"
        )

        start = time.time()
        code, stdout, stderr = nc.run(cmd, timeout=timeout)

        # 从板子 JSON 取 avg_inference_ms / frames_processed / mAP
        latency_ms = 0.0
        frames_done = 0
        map_value = 0.0
        detections = 0
        payload = {}
        try:
            for line in (stdout.split("\n") + stderr.split("\n")):
                line = line.strip()
                if line.startswith("{") and "\"avg_inference_ms\"" in line:
                    j = json.loads(line)
                    payload = j
                    ms = j.get("avg_inference_ms", 0)
                    if ms > 0:
                        latency_ms = float(ms)
                    frames_done = j.get("frames_processed", 0)
                    map_value = j.get("mAP", 0.0)
                    detections = j.get("detections", 0)
                    break
        except Exception:
            pass

        if latency_ms == 0.0 and frames_done == 0:
            print(f"  WARN node{node_id} 未返回 avg_inference_ms，使用 catalog 基准延迟")

        def read_coco_artifact(field: str, inline_field: str):
            inline = payload.get(inline_field)
            if inline is not None:
                return inline
            remote_path = payload.get(field)
            if not remote_path:
                return None
            remote_path = str(remote_path)
            if not remote_path.startswith("/"):
                remote_path = f"{sub}/{remote_path}"
            try:
                return json.loads(nc.read_text(remote_path))
            except Exception as exc:
                print(f"  WARN node{node_id} 无法读取 {field}: {exc}")
                return None

        coco_ground_truth = read_coco_artifact("coco_ground_truth_path", "coco_ground_truth")
        coco_detections = read_coco_artifact("coco_detections_path", "coco_detections")

        return {
            "success": code == 0,
            "node_id": node_id,
            "model_id": model_id,
            "frame_start": frame_start,
            "frame_end": frame_end,
            "latency_ms": latency_ms,
            "frames_processed": frames_done,
            "mAP": map_value,
            "detections": detections,
            "coco_ground_truth": coco_ground_truth,
            "coco_detections": coco_detections,
            "result_payload": payload,
            "stdout": stdout[-500:] if stdout else "",
            "stderr": stderr[-500:] if stderr else "",
        }
