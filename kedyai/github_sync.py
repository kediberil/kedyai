"""KedyAI için güvenli otomatik GitHub checkpoint senkronizasyonu (Google Colab / yerel).

Özellikler:
- Token hiçbir zaman `.git/config`, uzak URL veya log çıktılarına yazılmaz;
  yalnızca `git -c http.extraheader=...` üzerinden bellekten iletilir ve hata çıktıları maskelenir.
- `checkpoint.pt` boyutu `max_git_file_mb` (varsayılan 95 MB) altındaysa geçmişi şişirmeden
  tek commit'lik `weights` dalına (branch) force-push yapar.
- `checkpoint.pt` boyutu `max_git_file_mb` ve üzerindeyse (ör. `small` model ~130 MB),
  ağırlık dosyasını otomatik olarak GitHub Releases (`latest-checkpoint` etiketi) altına yükler
  ve `weights` dalına `tokenizer.json` + indirme bağlantılı `sync_info.json` gönderir.
- Yalnızca standart Python kütüphanesi ve `git` kullanır; ek paket gerektirmez.
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


class GitHubAutoSync:
    """Arka planda izlenen klasörlerdeki en yeni checkpoint'i GitHub'a senkronize eder."""

    def __init__(
        self,
        github_user: str,
        github_repo: str,
        token: str,
        watch_dirs: list[str | Path],
        branch: str = "weights",
        interval_sec: int = 60,
        max_git_file_mb: float = 95.0,
        release_tag: str = "latest-checkpoint",
    ) -> None:
        if not github_user or not github_repo:
            raise ValueError("github_user ve github_repo boş olamaz.")
        if not token:
            raise ValueError("GitHub token boş olamaz.")
        if interval_sec < 10:
            raise ValueError("interval_sec en az 10 saniye olmalıdır.")

        self.github_user = github_user.strip()
        self.github_repo = github_repo.strip()
        self._token = token.strip()
        self.watch_dirs = [Path(d) for d in watch_dirs]
        self.branch = branch
        self.interval_sec = interval_sec
        self.max_git_file_mb = float(max_git_file_mb)
        self.release_tag = release_tag

        self._raw_b64 = base64.b64encode(
            f"x-access-token:{self._token}".encode("utf-8")
        ).decode("ascii")
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._last_signature: tuple[str, int, int] | None = None

    @property
    def repo_url(self) -> str:
        return f"https://github.com/{self.github_user}/{self.github_repo}.git"

    @property
    def _api_base(self) -> str:
        return f"https://api.github.com/repos/{self.github_user}/{self.github_repo}"

    def _auth_header(self) -> str:
        return f"AUTHORIZATION: basic {self._raw_b64}"

    def _redact(self, text: str) -> str:
        """Token veya base64 kimlik bilgisini hata/log çıktılarından temizler."""
        if not text:
            return text
        cleaned = text
        if self._token:
            cleaned = cleaned.replace(self._token, "***")
        if self._raw_b64:
            cleaned = cleaned.replace(self._raw_b64, "***")
        return cleaned

    def _find_latest_checkpoint(self) -> tuple[Path, list[Path]] | None:
        """İzlenen klasörlerdeki en güncel checkpoint.pt ve eşlik eden dosyaları bulur."""
        candidates: list[tuple[tuple[int, int], Path, Path]] = []
        for watch_dir in self.watch_dirs:
            ckpt = watch_dir / "checkpoint.pt"
            if ckpt.is_file():
                st = ckpt.stat()
                candidates.append(((st.st_mtime_ns, st.st_size), watch_dir, ckpt))

        if not candidates:
            return None

        candidates.sort(key=lambda item: item[0], reverse=True)
        _, best_dir, best_ckpt = candidates[0]
        files: list[Path] = [best_ckpt]
        # Tokenizer ve sürekli öğrenme durum dosyalarını da ekle (oturumlar arası devam için)
        for extra_name, max_mb in (
            ("processed_shards.txt", 20.0),
            ("seen_hashes.txt", 25.0),
            ("tokenizer.json", 20.0),
            ("learned_articles.jsonl", 20.0),
            ("wiki_sft.jsonl", 25.0),
        ):
            extra = best_dir / extra_name
            if extra.is_file() and extra.stat().st_size <= max_mb * 1024 * 1024:
                files.append(extra)
        return best_dir, files

    def _file_signature(self, ckpt_path: Path) -> tuple[str, int, int]:
        st = ckpt_path.stat()
        return (str(ckpt_path.resolve()), st.st_mtime_ns, st.st_size)

    def _run_git(self, args: list[str], cwd: Path, use_auth: bool = False) -> subprocess.CompletedProcess[str]:
        cmd = ["git"]
        if use_auth:
            cmd.extend(["-c", f"http.extraheader={self._auth_header()}"])
        cmd.extend(args)
        return subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    def _push_branch_files(
        self,
        copy_files: list[Path],
        metadata: dict,
        commit_message: str,
    ) -> None:
        """Dosyaları geçici tek-commit dalına kopyalayıp GitHub'a force-push yapar."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            stage = Path(tmp)
            for src in copy_files:
                shutil.copy2(src, stage / src.name)

            (stage / "sync_info.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            commands = [
                (["init", "-b", self.branch], False),
                (["config", "user.name", "KedyAI AutoSync Bot"], False),
                (["config", "user.email", "bot@kedyai.local"], False),
                (["add", "-A"], False),
                (["commit", "-m", commit_message], False),
                (["push", "-f", self.repo_url, f"HEAD:{self.branch}"], True),
            ]
            for git_args, needs_auth in commands:
                res = self._run_git(git_args, cwd=stage, use_auth=needs_auth)
                if res.returncode != 0:
                    err = self._redact((res.stderr or res.stdout).strip())
                    raise RuntimeError(f"git {' '.join(git_args[:2])} başarısız: {err}")

    def _api_request(
        self,
        method: str,
        url: str,
        data: bytes | None = None,
        content_type: str = "application/json",
    ) -> dict | list | None:
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "KedyAI-AutoSync/1.0",
        }
        if data is not None:
            headers["Content-Type"] = content_type
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                raw = resp.read()
                if not raw:
                    return None
                return json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code == 404 and method == "GET":
                return None
            raise RuntimeError(
                self._redact(f"GitHub API HTTP {exc.code}: {body[:400]}")
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(self._redact(f"GitHub bağlantı hatası: {exc}")) from exc

    def _get_or_create_release(self) -> dict:
        tag_enc = urllib.parse.quote(self.release_tag, safe="")
        release = self._api_request("GET", f"{self._api_base}/releases/tags/{tag_enc}")
        if isinstance(release, dict) and release.get("id"):
            return release

        payload = json.dumps(
            {
                "tag_name": self.release_tag,
                "name": "KedyAI En Son Model Ağırlıkları",
                "body": "Colab eğitimi sırasında otomatik güncellenen en son KedyAI checkpoint dosyaları.",
                "draft": False,
                "prerelease": False,
            }
        ).encode("utf-8")
        created = self._api_request("POST", f"{self._api_base}/releases", data=payload)
        if not isinstance(created, dict) or not created.get("id"):
            raise RuntimeError("GitHub Release oluşturulamadı.")
        return created

    def _upload_release_assets(self, files: list[Path]) -> dict[str, str]:
        """Dosyaları GitHub Release altına yükler; aynı isimde eski dosya varsa silip yeniler."""
        release = self._get_or_create_release()
        existing_assets = {
            asset["name"]: asset["id"]
            for asset in release.get("assets", [])
            if isinstance(asset, dict) and "name" in asset and "id" in asset
        }
        upload_base = release["upload_url"].split("{", 1)[0]
        download_urls: dict[str, str] = {}

        for file_path in files:
            name = file_path.name
            if name in existing_assets:
                self._api_request("DELETE", f"{self._api_base}/releases/assets/{existing_assets[name]}")

            encoded_name = urllib.parse.quote(name, safe="")
            upload_url = f"{upload_base}?name={encoded_name}"
            file_bytes = file_path.read_bytes()
            ctype = "application/json" if file_path.suffix == ".json" else "application/octet-stream"
            result = self._api_request("POST", upload_url, data=file_bytes, content_type=ctype)
            if isinstance(result, dict) and result.get("browser_download_url"):
                download_urls[name] = result["browser_download_url"]
            else:
                download_urls[name] = (
                    f"https://github.com/{self.github_user}/{self.github_repo}"
                    f"/releases/download/{self.release_tag}/{encoded_name}"
                )
        return download_urls

    def _download_release_asset(self, asset_name: str, dest_path: Path) -> bool:
        """GitHub Release içindeki bir dosyayı (Private repo dahil) API üzerinden indirir."""
        tag_enc = urllib.parse.quote(self.release_tag, safe="")
        release = self._api_request("GET", f"{self._api_base}/releases/tags/{tag_enc}")
        if not isinstance(release, dict):
            return False

        asset_id: int | None = None
        for asset in release.get("assets", []):
            if isinstance(asset, dict) and asset.get("name") == asset_name:
                asset_id = int(asset["id"])
                break
        if asset_id is None:
            return False

        url = f"{self._api_base}/releases/assets/{asset_id}"
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {self._token}",
                "Accept": "application/octet-stream",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "KedyAI-AutoSync/1.0",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_dest = dest_path.with_suffix(dest_path.suffix + ".tmp")
                with open(tmp_dest, "wb") as out_f:
                    shutil.copyfileobj(resp, out_f)
                tmp_dest.replace(dest_path)
            return True
        except (urllib.error.HTTPError, urllib.error.URLError) as exc:
            raise RuntimeError(self._redact(f"Release indirme hatası ({asset_name}): {exc}")) from exc

    def restore_latest(self, target_dir: str | Path) -> bool:
        """GitHub'daki en son kaydedilen checkpoint ve öğrenme günlüğünü `target_dir` içine indirir.

        Colab oturumu sıfırlandığında önceki eğitimden kaldığı yerden devam etmek için kullanılır.
        Başarılı şekilde `checkpoint.pt` + `tokenizer.json` geri yüklendiyse True döner.
        """
        dest = Path(target_dir)
        dest.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            stage = Path(tmp) / "weights_clone"
            res = self._run_git(
                ["clone", "--depth", "1", "--branch", self.branch, self.repo_url, str(stage)],
                cwd=Path(tmp),
                use_auth=True,
            )
            if res.returncode != 0:
                return False

            sync_info_path = stage / "sync_info.json"
            sync_info: dict = {}
            if sync_info_path.is_file():
                try:
                    sync_info = json.loads(sync_info_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    sync_info = {}

            # Branch içindeki mevcut dosyaları hedef klasöre kopyala
            for fname in ("checkpoint.pt", "tokenizer.json", "learned_articles.jsonl",
                          "wiki_sft.jsonl", "processed_shards.txt", "seen_hashes.txt"):
                src = stage / fname
                if src.is_file():
                    shutil.copy2(src, dest / fname)

            # Eğer ağırlık Release'teyse (>95 MB) API üzerinden indir
            if sync_info.get("mode") == "github_release" or not (dest / "checkpoint.pt").is_file():
                self._download_release_asset("checkpoint.pt", dest / "checkpoint.pt")
                if not (dest / "tokenizer.json").is_file():
                    self._download_release_asset("tokenizer.json", dest / "tokenizer.json")

        restored = (dest / "checkpoint.pt").is_file() and (dest / "tokenizer.json").is_file()
        if restored:
            self._last_signature = self._file_signature(dest / "checkpoint.pt")
        return restored

    def sync_now(self, force: bool = False) -> bool:
        """Yeni veya değişmiş checkpoint varsa GitHub'a yükler. Yükleme yapıldıysa True döner."""
        with self._lock:
            found = self._find_latest_checkpoint()
            if found is None:
                return False

            source_dir, files = found
            ckpt_path = files[0]
            sig = self._file_signature(ckpt_path)
            if not force and sig == self._last_signature:
                return False

            ckpt_size_mb = ckpt_path.stat().st_size / (1024 * 1024)
            use_release = ckpt_size_mb >= self.max_git_file_mb
            timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            file_meta = [
                {"name": p.name, "size_mb": round(p.stat().st_size / (1024 * 1024), 2)}
                for p in files
            ]

            metadata: dict = {
                "updated_at": timestamp,
                "source_dir": str(source_dir),
                "mode": "github_release" if use_release else "git_branch",
                "files": file_meta,
            }

            if use_release:
                release_files = [p for p in files if p.name in ("checkpoint.pt", "tokenizer.json")]
                download_urls = self._upload_release_assets(release_files)
                metadata["release_tag"] = self.release_tag
                metadata["download_urls"] = download_urls
                # Branch'e yalnızca küçük dosyaları (tokenizer, günlükler) ve indirme bilgisini koy
                branch_files = [p for p in files if p.name != "checkpoint.pt"]
                commit_msg = f"Otomatik KedyAI senkronizasyonu (Release: {self.release_tag}, {timestamp})"
                self._push_branch_files(branch_files, metadata, commit_msg)
            else:
                commit_msg = f"Otomatik KedyAI checkpoint güncellemesi ({timestamp})"
                self._push_branch_files(files, metadata, commit_msg)

            self._last_signature = sig
            return True

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                if self.sync_now():
                    print(f"[GitHub Sync] Güncellendi ({time.strftime('%H:%M:%S')})")
            except Exception as exc:
                print(f"[GitHub Sync] Hata: {self._redact(str(exc))}")
            self._stop_event.wait(self.interval_sec)

    def start(self) -> None:
        """Arka planda periyodik senkronizasyon iş parçacığını başlatır."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="kedyai-github-sync", daemon=True)
        self._thread.start()

    def stop(self, final_sync: bool = True) -> None:
        """Arka plan senkronizasyonunu durdurur ve istenirse son bir senkronizasyon yapar."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        if final_sync:
            try:
                if self.sync_now(force=False):
                    print(f"[GitHub Sync] Son güncelleme gönderildi ({time.strftime('%H:%M:%S')})")
            except Exception as exc:
                print(f"[GitHub Sync] Son senkronizasyon hatası: {self._redact(str(exc))}")
