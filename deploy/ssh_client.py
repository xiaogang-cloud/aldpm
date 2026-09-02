"""SSH 连接池：管理到三块 Jetson 板子的 SSH 连接"""
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import paramiko


@dataclass
class NodeConnection:
    node_id: int
    name: str          # "node0" / "node1" / "node2"
    host: str
    username: str
    password: str = ""
    key_path: str = ""

    _client: Optional[paramiko.SSHClient] = None

    def connect(self, timeout: float = 10.0) -> bool:
        try:
            c = paramiko.SSHClient()
            c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            if self.key_path:
                c.connect(self.host, username=self.username, key_filename=self.key_path, timeout=timeout)
            else:
                c.connect(self.host, username=self.username, password=self.password, timeout=timeout)
            self._client = c
            return True
        except Exception as e:
            print(f"[{self.name}] SSH 连接失败: {e}")
            self._client = None
            return False

    @property
    def client(self) -> Optional[paramiko.SSHClient]:
        return self._client

    @property
    def connected(self) -> bool:
        return self._client is not None and self._client.get_transport() is not None and self._client.get_transport().is_active()

    def run(self, cmd: str, timeout: float = 15.0) -> Tuple[int, str, str]:
        """在远程节点上执行命令，返回 (exit_code, stdout, stderr)"""
        if not self.connected:
            return -1, "", "未连接"
        try:
            _, stdout, stderr = self._client.exec_command(cmd, timeout=timeout)
            out = stdout.read().decode("utf-8", errors="replace").strip()
            err = stderr.read().decode("utf-8", errors="replace").strip()
            exit_code = stdout.channel.recv_exit_status()
            return exit_code, out, err
        except Exception as e:
            return -1, "", str(e)

    def file_exists(self, remote_path: str) -> bool:
        code, out, _ = self.run(f"test -f {remote_path} && echo YES || echo NO")
        return "YES" in out

    def read_text(self, remote_path: str) -> str:
        """Read one explicitly named remote artifact over SFTP."""
        if not self.connected or self._client is None:
            raise ConnectionError("node is not connected")
        sftp = self._client.open_sftp()
        try:
            with sftp.open(remote_path, "r") as stream:
                value = stream.read()
                return value.decode("utf-8") if isinstance(value, bytes) else value
        finally:
            sftp.close()

    def close(self):
        if self._client:
            self._client.close()
            self._client = None


class SSHConnectionPool:
    """管理三块 Jetson 板子的 SSH 连接"""

    def __init__(self, nodes: list):
        self.nodes: Dict[int, NodeConnection] = {}
        for n in nodes:
            nc = NodeConnection(
                node_id=n["node_id"], name=n["name"],
                host=n["host"], username=n["username"],
                password=n.get("password", ""), key_path=n.get("key_path", ""),
            )
            self.nodes[n["node_id"]] = nc

    def connect_all(self) -> Dict[int, bool]:
        results = {}
        for nid, nc in self.nodes.items():
            print(f"  连接 {nc.name} ({nc.host})...")
            ok = nc.connect()
            results[nid] = ok
            if ok:
                print(f"    {nc.name} [OK] connected")
            else:
                print(f"    {nc.name} ✗ 失败")
        return results

    def get(self, node_id: int) -> Optional[NodeConnection]:
        return self.nodes.get(node_id)

    def check_health(self) -> list:
        """快速检查所有节点连通性，返回失败节点 ID 列表"""
        failed = []
        for nid, nc in self.nodes.items():
            if not nc.connected:
                failed.append(nid)
                continue
            code, out, _ = nc.run("echo OK", timeout=5.0)
            if "OK" not in out:
                failed.append(nid)
        return failed

    def close_all(self):
        for nc in self.nodes.values():
            nc.close()
