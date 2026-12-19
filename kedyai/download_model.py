"""GitHub'daki en güncel KedyAI modelini (weights dalı / Releases) yereldeki bilgisayara indirir.

Örnek kullanım:
    python -m kedyai.download_model
    python -m kedyai.download_model --out-dir checkpoints/wiki
"""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path

from kedyai.github_sync import GitHubAutoSync

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GitHub'daki son KedyAI modelini bilgisayara indir")
    parser.add_argument("--user", default="kediberil", help="GitHub kullanıcı adı")
    parser.add_argument("--repo", default="kedyai", help="GitHub repo adı")
    parser.add_argument("--branch", default="weights", help="Ağırlık dalı adı")
    parser.add_argument("--release-tag", default="latest-checkpoint", help="Release etiketi")
    parser.add_argument("--out-dir", default="checkpoints/wiki", help="İndirilecek hedef klasör")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not token:
        token = getpass.getpass("GitHub Token (ekranda görünmez): ").strip()
    if not token:
        raise SystemExit("Hata: Geçerli bir GitHub token girilmedi.")

    syncer = GitHubAutoSync(
        github_user=args.user,
        github_repo=args.repo,
        token=token,
        watch_dirs=[args.out_dir],
        branch=args.branch,
        release_tag=args.release_tag,
    )
    target = Path(args.out_dir)
    print(f"GitHub ({args.user}/{args.repo}) üzerinden son KedyAI modeli indiriliyor...", flush=True)
    ok = syncer.restore_latest(target)
    if not ok:
        raise SystemExit("Model indirilemedi! Token yetkilerini ve weights/Releases durumunu kontrol edin.")

    ckpt = target / "checkpoint.pt"
    tok = target / "tokenizer.json"
    print(
        f"İndirme tamamlandı!\n"
        f"  checkpoint.pt : {ckpt} ({ckpt.stat().st_size / (1024 * 1024):.1f} MB)\n"
        f"  tokenizer.json: {tok}\n"
        f"\nİnternetsiz sohbet için:\n"
        f"  .\\.venv\\Scripts\\python.exe -m kedyai.chat --checkpoint {ckpt} --tokenizer {tok} --temperature 0.45 --max-tokens 180",
        flush=True,
    )


if __name__ == "__main__":
    main()
