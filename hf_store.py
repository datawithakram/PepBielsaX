"""
hf_store.py
───────────
Hugging Face Dataset as a persistent processed-messages store.

Replaces SQLite (ProcessedMsgDB) for cloud deployments where the filesystem
is ephemeral (e.g. Render free tier).

How it works
────────────
• On startup  → pulls the latest processed_messages.json from the HF dataset
• On write    → appends the new record locally and pushes to HF every N writes
  (batching avoids hitting the HF API on every single message)
• On shutdown → final push to ensure nothing is lost

Requirements
────────────
  pip install huggingface_hub

Environment variables (add to .env / Render env vars)
───────────────────────────────────────────────────────
  HF_TOKEN        — HF write token  (Settings → Access Tokens → New token)
  HF_DATASET_REPO — e.g. "yourname/pepbielsa-processed"   (must exist or will be created)
  HF_PUSH_EVERY   — push to HF every N marks (default: 20)
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Optional, Set, Tuple

log = logging.getLogger("telegram_monitor.hf_store")

# ── The local cache file (only lives in RAM on ephemeral hosts) ───────────────
_LOCAL_JSON = Path("./processed_messages_cache.json")
_HF_FILENAME = "processed_messages.json"


class HFProcessedMsgStore:
    """
    Drop-in replacement for ProcessedMsgDB that persists to a
    Hugging Face dataset repository instead of SQLite.

    Usage mirrors ProcessedMsgDB:
        store = HFProcessedMsgStore()
        store.open()          # pull from HF
        store.is_processed(channel_id, msg_id)
        store.mark_processed(channel_id, msg_id)
        store.close()         # final push to HF
    """

    def __init__(
        self,
        hf_token: str,
        repo_id: str,
        push_every: int = 20,
    ) -> None:
        self._token = hf_token
        self._repo_id = repo_id
        self._push_every = push_every

        # In-memory set of (channel_id, message_id) tuples
        self._processed: Set[Tuple[str, int]] = set()
        self._pending_pushes: int = 0
        self._api = None  # huggingface_hub.HfApi, set in open()

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def open(self) -> None:
        """Pull the latest snapshot from Hugging Face and load into memory."""
        try:
            from huggingface_hub import HfApi, hf_hub_download
            self._api = HfApi(token=self._token)

            # Ensure the dataset repo exists
            try:
                self._api.repo_info(repo_id=self._repo_id, repo_type="dataset")
                log.info("HF dataset repo found: %s", self._repo_id)
            except Exception:
                log.info("Creating HF dataset repo: %s", self._repo_id)
                self._api.create_repo(
                    repo_id=self._repo_id,
                    repo_type="dataset",
                    private=True,
                    exist_ok=True,
                )

            # Try to download existing data
            try:
                local_path = hf_hub_download(
                    repo_id=self._repo_id,
                    filename=_HF_FILENAME,
                    repo_type="dataset",
                    token=self._token,
                )
                with open(local_path, "r", encoding="utf-8") as f:
                    records = json.load(f)
                for r in records:
                    self._processed.add((r["channel_id"], r["message_id"]))
                log.info(
                    "Loaded %d processed messages from HF dataset.",
                    len(self._processed),
                )
            except Exception:
                log.info("No existing data in HF dataset — starting fresh.")

        except ImportError:
            log.error(
                "huggingface_hub not installed. Run: pip install huggingface_hub"
            )
            raise

    def close(self) -> None:
        """Push any pending writes to HF before shutdown."""
        if self._pending_pushes > 0:
            self._push_to_hf()
            log.info("Final HF push completed on shutdown.")

    # ── Public API (matches ProcessedMsgDB interface) ─────────────────────────

    def is_processed(self, channel_id: str, message_id: int) -> bool:
        return (channel_id, message_id) in self._processed

    def mark_processed(self, channel_id: str, message_id: int) -> None:
        self._processed.add((channel_id, message_id))
        self._pending_pushes += 1

        if self._pending_pushes >= self._push_every:
            self._push_to_hf()
            self._pending_pushes = 0

    def prune(self, keep_days: int = 30) -> int:
        """
        HF store doesn't track timestamps (to keep the format simple).
        This is a no-op stub for API compatibility.
        """
        return 0

    # ── Internal ──────────────────────────────────────────────────────────────

    def _push_to_hf(self) -> None:
        """Serialize in-memory set and upload to HF dataset."""
        if self._api is None:
            return

        records = [
            {"channel_id": ch, "message_id": mid}
            for (ch, mid) in self._processed
        ]

        # Write to local temp file first
        _LOCAL_JSON.write_text(
            json.dumps(records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        try:
            self._api.upload_file(
                path_or_fileobj=str(_LOCAL_JSON),
                path_in_repo=_HF_FILENAME,
                repo_id=self._repo_id,
                repo_type="dataset",
                commit_message=f"Update: {len(records)} processed messages",
            )
            log.info(
                "✓ Pushed %d records to HF dataset (%s)",
                len(records),
                self._repo_id,
            )
        except Exception as exc:
            log.error("Failed to push to HF dataset: %s", exc)
